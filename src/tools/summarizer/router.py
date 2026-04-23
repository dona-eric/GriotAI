from __future__ import annotations

import pathlib
from urllib.parse import urlparse

from .state import AgentState

TABULAR_EXT = {".csv", ".xlsx", ".xls"}
OCR_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


def _is_url(value: str) -> bool:
    try:
        parsed = urlparse(value.strip())
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def _looks_like_raw_text(value: str) -> bool:
    s = value.strip()
    if not s:
        return False
    # Heuristique simple : texte long, multi-mots, sans extension de fichier.
    has_space = " " in s
    has_newline = "\n" in s
    ext = pathlib.Path(s).suffix.lower()
    return (has_space or has_newline) and ext == "" and not _is_url(s)


def _classify_source(source: str) -> str:
    if _is_url(source):
        return "generic_extraction"
    if _looks_like_raw_text(source):
        return "generic_extraction"

    ext = pathlib.Path(source).suffix.lower()
    if ext in TABULAR_EXT:
        return "tabular_analysis"
    if ext in OCR_EXT:
        return "ocr_or_pdf_extraction"
    return "generic_extraction"


def router_node(state: AgentState) -> dict:
    """
    Route les entrées vers les nœuds spécialisés :
    - tabular_analysis
    - ocr_or_pdf_extraction
    - generic_extraction (URLs, texte brut, docs divers)
    """
    sources = state.get("input_sources") or state.get("input_files") or []

    instructions: list[dict] = []
    errors: list[str] = []

    for idx, raw in enumerate(sources, start=1):
        source = str(raw).strip() if raw is not None else ""
        if not source:
            errors.append(f"Source #{idx} vide ignorée.")
            continue

        route_type = _classify_source(source)

        instructions.append(
            {
                "source": source,
                "file": source,  # Compatibilité avec les nœuds existants
                "type": route_type,
                "method": "router",
            }
        )

    return {
        "extracted_data": instructions,
        "errors": errors,
        "current_step": f"routing_done:{len(instructions)}_sources",
    }
