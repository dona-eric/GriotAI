from __future__ import annotations

import pathlib
from typing import Any

from core.loader import SourceType, load_source

from .state import AgentState

MAX_CHARS_PER_SOURCE = 300_000


def _safe_join_contents(parts: list[str], max_chars: int = MAX_CHARS_PER_SOURCE) -> str:
    merged = "\n\n".join(p for p in parts if p and p.strip())
    if len(merged) <= max_chars:
        return merged
    return (
        merged[:max_chars]
        + "\n\n[... contenu tronqué pour rester dans les limites de traitement ...]"
    )


def _detect_source_type(source: str) -> SourceType | None:
    s = source.strip()
    if s.startswith(("http://", "https://")):
        return SourceType.URL

    # Si la source ne correspond pas à un fichier existant,
    # on la traite comme texte brut.
    if not pathlib.Path(s).exists():
        return SourceType.TEXT

    return None  # auto-detect côté loader


def generic_extractor_node(state: AgentState) -> dict[str, Any]:
    """
    Charge toutes les sources routées en `generic_extraction` et renvoie
    des enregistrements normalisés dans extracted_data.
    """
    routed_items = [
        item
        for item in state.get("extracted_data", [])
        if item.get("type") == "generic_extraction"
    ]

    if not routed_items:
        return {"current_step": "generic_extraction_skipped"}

    extracted: list[dict[str, Any]] = []
    errors: list[str] = []

    for item in routed_items:
        source = str(item.get("source") or item.get("file") or "").strip()
        if not source:
            errors.append("generic_extractor: source manquante.")
            continue

        source_type = _detect_source_type(source)
        result = load_source(source, source_type=source_type)

        if not result.ok:
            errors.append(f"generic_extractor[{source}] -> {result.error}")
            continue

        chunks = [
            doc.page_content
            for doc in result.documents
            if getattr(doc, "page_content", None)
        ]
        content = _safe_join_contents(chunks)

        extracted.append(
            {
                "source": source,
                "file": source,  # compat rétro avec les autres nœuds
                "type": "generic_extraction",
                "method": "load_source",
                "source_type": result.source_type.name.lower(),
                "content": content,
            }
        )

    return {
        "extracted_data": extracted,
        "errors": errors,
        "current_step": f"generic_extraction_done:{len(extracted)}",
    }
