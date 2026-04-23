from __future__ import annotations

import base64
from pathlib import Path
from typing import Iterable

from openai import OpenAI
from pypdf import PdfReader

from core.config import OPENAI_API_KEY, OPENAI_API_URL

from .state import AgentState

VISION_MODEL = "gpt-5.4"

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
    ".tiff",
    ".tif",
}

MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
}


def _get_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY manquant pour OCR vision.")
    return OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_API_URL)


def _append_error(errors: list[str], source: str, message: str) -> None:
    errors.append(f"[ocr_processor] {source} -> {message}")


def _vision_extract_image_bytes(image_bytes: bytes, mime_type: str) -> str:
    client = _get_client()
    payload = base64.b64encode(image_bytes).decode("utf-8")

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Retranscris tout le texte visible. "
                            "Si c'est un tableau, rends-le en Markdown propre. "
                            "Garde la structure logique du document."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{payload}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        max_tokens=4096,
    )
    return (response.choices[0].message.content or "").strip()


def _vision_extract_image_file(path: str) -> str:
    ext = Path(path).suffix.lower()
    mime = MIME_BY_EXT.get(ext, "image/png")
    with open(path, "rb") as f:
        data = f.read()
    return _vision_extract_image_bytes(data, mime)


def _iter_page_images(page) -> Iterable[tuple[bytes, str]]:
    # pypdf expose généralement page.images (liste d'objets image)
    for image in getattr(page, "images", []):
        raw = getattr(image, "data", None)
        if not raw:
            continue

        image_name = str(getattr(image, "name", "") or "").lower()
        ext = Path(image_name).suffix.lower()
        mime = MIME_BY_EXT.get(ext, "image/png")
        yield raw, mime


def _extract_pdf_page(page, page_idx: int, errors: list[str], source: str) -> str:
    text = (page.extract_text() or "").strip()
    if text:
        return f"[Page {page_idx}]\n{text}"

    # Fallback OCR vision sur images embarquées
    ocr_chunks: list[str] = []
    for img_idx, (img_bytes, mime) in enumerate(_iter_page_images(page), start=1):
        try:
            extracted = _vision_extract_image_bytes(img_bytes, mime)
            if extracted:
                ocr_chunks.append(f"[Image {img_idx}]\n{extracted}")
        except Exception as exc:
            _append_error(
                errors, source, f"page={page_idx} image={img_idx} vision_error={exc}"
            )

    if ocr_chunks:
        return f"[Page {page_idx} - OCR fallback]\n" + "\n\n".join(ocr_chunks)

    return f"[Page {page_idx}] Aucun texte détecté."


def _extract_pdf_with_fallback(path: str, errors: list[str]) -> str:
    reader = PdfReader(path)
    page_outputs: list[str] = []

    for idx, page in enumerate(reader.pages, start=1):
        try:
            page_outputs.append(_extract_pdf_page(page, idx, errors, path))
        except Exception as exc:
            _append_error(errors, path, f"page={idx} extract_error={exc}")
            page_outputs.append(f"[Page {idx}] Erreur d'extraction.")

    return "\n\n".join(page_outputs).strip()


def ocr_processor_node(state: AgentState) -> dict:
    """
    Traite les sources routées en OCR/PDF:
    - PDF: extraction texte native + fallback OCR vision page/image si vide.
    - Images: OCR vision direct.
    Accumule les erreurs dans `errors`.
    """
    routed = [
        item
        for item in state.get("extracted_data", [])
        if item.get("type") == "ocr_or_pdf_extraction"
    ]

    if not routed:
        return {"current_step": "ocr_skipped"}

    new_extractions: list[dict] = []
    errors: list[str] = []

    for item in routed:
        source = str(item.get("source") or item.get("file") or "").strip()
        if not source:
            _append_error(errors, "<unknown>", "source manquante")
            continue

        ext = Path(source).suffix.lower()
        method = "unknown"
        content = ""

        try:
            if ext == ".pdf":
                method = "pypdf_then_vision_fallback"
                content = _extract_pdf_with_fallback(source, errors)
            elif ext in IMAGE_EXTENSIONS:
                method = "vision_llm"
                content = _vision_extract_image_file(source)
            else:
                method = "unsupported_ocr_format"
                _append_error(errors, source, f"format non supporté: {ext}")
                content = ""

            new_extractions.append(
                {
                    "source": source,
                    "file": source,  # compat rétro
                    "type": "ocr_or_pdf_extraction",
                    "method": method,
                    "content": content,
                }
            )

        except Exception as exc:
            _append_error(errors, source, str(exc))
            new_extractions.append(
                {
                    "source": source,
                    "file": source,
                    "type": "ocr_or_pdf_extraction",
                    "method": "ocr_error",
                    "content": "",
                    "error": str(exc),
                }
            )

    return {
        "extracted_data": new_extractions,
        "errors": errors,
        "current_step": f"ocr_completed:{len(new_extractions)}",
    }
