from __future__ import annotations

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

from core.config import OPENAI_API_KEY, OPENAI_API_URL

from .state import AgentState

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_API_URL,
)

# Modèles (ajuste selon ton provider)
MAP_MODEL = "gpt-5.4-mini"
REDUCE_MODEL = "gpt-5.4-mini"
FINAL_MODEL = "gpt-5.4"

# Paramètres long contexte
CHUNK_SIZE = 12000
CHUNK_OVERLAP = 700
REDUCE_BATCH_SIZE = 8
MAX_REDUCE_ROUNDS = 8


def _llm_summarize(system_prompt: str, user_prompt: str, model: str) -> str:
    """Appel LLM standardisé avec fallback si clé absente."""
    if not OPENAI_API_KEY:
        # Fallback local minimal
        return user_prompt[:4000]

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return (response.choices[0].message.content or "").strip()


def _build_observations(items: list[dict]) -> list[str]:
    """Normalise les observations à partir des nœuds précédents."""
    observations: list[str] = []
    for item in items:
        source = item.get("source") or item.get("file") or "source_inconnue"
        content = item.get("content") or item.get("interpretation") or item.get("stats")
        if content and str(content).strip():
            observations.append(
                f"SOURCE: {source}\nTYPE: {item.get('type', 'unknown')}\n\n{content}"
            )
    return observations


def _map_summaries(chunks: List[str]) -> list[str]:
    summaries: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        summary = _llm_summarize(
            system_prompt=(
                "Tu es un analyste expert. "
                "Résume fidèlement ce fragment sans halluciner. "
                "Conserve faits, chiffres, dates, décisions et risques."
            ),
            user_prompt=f"[Chunk {idx}/{len(chunks)}]\n\n{chunk}",
            model=MAP_MODEL,
        )
        if summary:
            summaries.append(summary)
    return summaries


def _reduce_once(summaries: list[str]) -> list[str]:
    """Réduit une liste de résumés en une liste plus courte (batching)."""
    reduced: list[str] = []
    for i in range(0, len(summaries), REDUCE_BATCH_SIZE):
        batch = summaries[i : i + REDUCE_BATCH_SIZE]
        merged = "\n\n---\n\n".join(batch)
        reduced_summary = _llm_summarize(
            system_prompt=(
                "Fusionne plusieurs résumés partiels en supprimant les redondances. "
                "Préserve les éléments critiques (faits, chiffres, dates, décisions)."
            ),
            user_prompt=merged,
            model=REDUCE_MODEL,
        )
        if reduced_summary:
            reduced.append(reduced_summary)
    return reduced


def _iterative_reduce(summaries: list[str]) -> tuple[str, int]:
    """
    Réduction hiérarchique itérative:
    - passe successive par batch jusqu'à obtenir un seul condensé
    - ou arrêt de sécurité après MAX_REDUCE_ROUNDS
    """
    current = summaries[:]
    rounds = 0

    while len(current) > 1 and rounds < MAX_REDUCE_ROUNDS:
        current = _reduce_once(current)
        rounds += 1
        if not current:
            break

    condensed = current[0] if current else ""
    return condensed, rounds


def summarizer_node(state: AgentState):
    """
    Résumé hiérarchique long-contexte:
    1) Collecte des observations multi-sources
    2) Chunking
    3) Map summaries
    4) Réduction itérative
    5) Synthèse finale structurée
    """
    extracted_data = state.get("extracted_data", [])
    errors = []

    observations = _build_observations(extracted_data)
    if not observations:
        msg = "Aucun contenu exploitable pour générer un résumé."
        return {
            "final_report": msg,
            "errors": [msg],
            "current_step": "summarized_empty",
        }

    full_context = "\n\n=== SOURCE BREAK ===\n\n".join(observations)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(full_context)

    if not chunks:
        msg = "Le contexte est vide après prétraitement."
        return {
            "final_report": msg,
            "errors": [msg],
            "current_step": "summarized_empty_after_split",
        }

    # MAP
    map_summaries = _map_summaries(chunks)
    if not map_summaries:
        msg = "Échec de la phase map: aucun résumé partiel généré."
        return {
            "final_report": msg,
            "errors": [msg],
            "current_step": "summarized_map_failed",
        }

    # REDUCE itératif
    condensed, rounds = _iterative_reduce(map_summaries)
    if not condensed:
        # fallback: concat partiel si réduction KO
        condensed = "\n\n".join(map_summaries[:10])
        errors.append("Réduction incomplète, fallback concaténation partielle activé.")

    # FINAL synthesis
    final_report = _llm_summarize(
        system_prompt=(
            "Tu es GriotAI.\n"
            "Rédige un rapport structuré en français avec sections:\n"
            "1) Vue d'ensemble\n"
            "2) Faits & chiffres clés\n"
            "3) Analyse SWOT\n"
            "4) Décisions, résultats, causes\n"
            "5) Risques, éthique, gouvernance\n"
            "6) Recommandations actionnables\n"
            "Reste factuel, précis et synthétique."
        ),
        user_prompt=f"<context>\n{condensed}\n</context>",
        model=FINAL_MODEL,
    )

    if not final_report:
        final_report = condensed[:8000]
        errors.append("Synthèse finale vide, fallback sur le condensé intermédiaire.")

    return {
        "final_report": final_report,
        "errors": errors,
        "current_step": f"summarized_hierarchical:chunks={len(chunks)};reduce_rounds={rounds}",
    }
