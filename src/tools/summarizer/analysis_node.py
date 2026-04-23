from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI

from core.config import OPENAI_API_KEY, OPENAI_API_URL

from .state import AgentState

# Modèles / limites
TABULAR_MODEL = "gpt-5.4-mini"
MAX_ROWS_PROMPT = 40
MAX_COLS_PROMPT = 25
MAX_OUTPUT_CHARS = 120_000


client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_API_URL)


def _clip(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[... contenu tronqué pour limiter la taille ...]"


def _to_table_text(df: pd.DataFrame, with_index: bool = False) -> str:
    """
    Rend un DataFrame lisible dans le prompt.
    - to_markdown si disponible
    - fallback to_string sinon
    """
    if df.empty:
        return "DataFrame vide."
    try:
        return df.to_markdown(index=with_index)
    except Exception:
        return df.to_string(index=with_index)


def _read_csv_robust(path: str) -> pd.DataFrame:
    """
    Lecture CSV robuste:
    - essaie plusieurs encodages
    - ignore lignes cassées
    """
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    last_error: Exception | None = None

    for enc in encodings:
        try:
            return pd.read_csv(
                path, encoding=enc, on_bad_lines="skip", low_memory=False
            )
        except Exception as exc:
            last_error = exc

    raise ValueError(
        f"Impossible de lire le CSV ({path}). Dernière erreur: {last_error}"
    )


def _read_excel_robust(path: str) -> pd.DataFrame:
    """
    Lecture Excel robuste:
    - lit toutes les feuilles
    - concatène avec colonne __sheet__ pour garder l'origine
    """
    xls = pd.ExcelFile(path, engine="openpyxl")
    if not xls.sheet_names:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for sheet in xls.sheet_names:
        try:
            sdf = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
            if not sdf.empty:
                sdf["__sheet__"] = sheet
            frames.append(sdf)
        except Exception:
            # On n'échoue pas toute l'analyse si une feuille est cassée
            continue

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _read_table(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return _read_csv_robust(path)
    if suffix in {".xlsx", ".xls"}:
        return _read_excel_robust(path)
    raise ValueError(f"Format tabulaire non supporté: {suffix}")


def _build_prompt(file_path: str, df: pd.DataFrame) -> tuple[str, str]:
    """
    Prépare les contenus envoyés au LLM en limitant le volume.
    """
    if df.empty:
        head_text = "Aucune donnée exploitable (table vide)."
        stats_text = "Pas de statistiques disponibles."
        shape = "(0, 0)"
        columns: list[str] = []
    else:
        sampled = df.iloc[:MAX_ROWS_PROMPT, :MAX_COLS_PROMPT]
        stats_source = df.iloc[:, :MAX_COLS_PROMPT]
        shape = str(df.shape)
        columns = [str(c) for c in df.columns[:MAX_COLS_PROMPT]]

        head_text = _to_table_text(sampled, with_index=False)

        try:
            stats_df = stats_source.describe(include="all").transpose()
            stats_text = _to_table_text(stats_df, with_index=True)
        except Exception:
            stats_text = "Statistiques indisponibles pour ce jeu de données."

    system_prompt = (
        "Tu es un analyste de données senior. "
        "Tu dois produire une analyse factuelle, concise et orientée métier."
    )

    user_prompt = f"""
FICHIER: {file_path}
SHAPE: {shape}
COLONNES (échantillon): {columns}

EXTRAIT (lignes/colonnes limitées):
{head_text}

STATISTIQUES DESCRIPTIVES:
{stats_text}

Tâches:
1) Identifier les tendances majeures.
2) Identifier anomalies, outliers ou points saillants.
3) Donner une lecture métier utile pour décision.
4) Mentionner limites de qualité/complétude des données.
5) Proposer 3 actions concrètes.
""".strip()

    return system_prompt, _clip(user_prompt)


def _local_fallback_summary(file_path: str, df: pd.DataFrame) -> str:
    """
    Résumé local si la clé API n'est pas disponible.
    """
    if df.empty:
        return f"{file_path}: dataset vide ou non exploitable."
    return (
        f"{file_path}: {df.shape[0]} lignes, {df.shape[1]} colonnes. "
        f"Colonnes principales: {list(df.columns[:10])}. "
        "Résumé LLM non généré (clé API absente)."
    )


def tabular_analyst_node(state: AgentState) -> dict[str, Any]:
    """
    Analyse les fichiers tabulaires (CSV/XLS/XLSX) de façon robuste,
    puis enrichit via LLM.
    """
    new_analytics: list[dict[str, Any]] = []
    errors: list[str] = []

    items = [
        item
        for item in state.get("extracted_data", [])
        if item.get("type") == "tabular_analysis"
    ]

    if not items:
        return {"current_step": "analysis_skipped"}

    for item in items:
        file_path = item.get("source") or item.get("file")
        if not file_path:
            errors.append("tabular_analyst: source/file manquant.")
            continue

        try:
            df = _read_table(file_path)
            system_prompt, user_prompt = _build_prompt(file_path, df)

            if OPENAI_API_KEY:
                response = client.chat.completions.create(
                    model=TABULAR_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                interpretation = (response.choices[0].message.content or "").strip()
                method = "pandas_plus_llm"
            else:
                interpretation = _local_fallback_summary(file_path, df)
                method = "pandas_only"

            # On garde aussi un résumé stat local pour traçabilité
            if df.empty:
                stats_summary = "Dataset vide."
            else:
                numeric_cols = df.select_dtypes(include="number").columns.tolist()
                stats_summary = (
                    f"shape={df.shape}; "
                    f"numeric_cols={numeric_cols[:10]}; "
                    f"nulls_total={int(df.isna().sum().sum())}"
                )

            new_analytics.append(
                {
                    "source": file_path,
                    "file": file_path,
                    "type": "tabular_analysis",
                    "stats": stats_summary,
                    "interpretation": interpretation,
                    "content": interpretation,
                    "method": method,
                }
            )

        except Exception as exc:
            errors.append(f"tabular_analyst[{file_path}]: {exc}")

    return {
        "extracted_data": new_analytics,
        "errors": errors,
        "current_step": f"analysis_completed:{len(new_analytics)}",
    }
