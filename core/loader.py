import base64
import os
import pathlib
import re
import tempfile
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable

from groq import Groq
from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyMuPDFLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredEPubLoader,
    UnstructuredExcelLoader,
    UnstructuredHTMLLoader,
    UnstructuredMarkdownLoader,
    UnstructuredPowerPointLoader,
    WebBaseLoader,
    YoutubeLoader,
)
from langchain_core.documents import Document

try:
    from pydub import AudioSegment
except Exception:
    AudioSegment = None

from core.config import GROQ_API_KEY, setup_logger

logger = setup_logger()

# ============ FONCTION POUR CHARGER LE FICHIER ============


def _load_pdf(path: str) -> list[Document]:
    """PyMuPDF — meilleure extraction de texte que PyPDF (tableaux, colonnes)."""
    return PyMuPDFLoader(path).load()


def _load_pdf_fallback(path: str) -> list[Document]:
    """Fallback si PyMuPDF non installé."""

    return PyPDFLoader(path).load()


def _load_docx(path: str) -> list[Document]:
    return Docx2txtLoader(path).load()


def _load_txt(path: str) -> list[Document]:
    # autodetect encoding pour éviter les erreurs UTF-8
    return TextLoader(path, autodetect_encoding=True).load()


def _load_markdown(path: str) -> list[Document]:
    return UnstructuredMarkdownLoader(path).load()


def _load_csv(path: str) -> list[Document]:
    """Chaque ligne devient un Document séparé — pratique pour la recherche."""
    return CSVLoader(path, autodetect_encoding=True).load()


def _load_excel(path: str) -> list[Document]:
    return UnstructuredExcelLoader(path, mode="elements").load()


def _load_pptx(path: str) -> list[Document]:
    return UnstructuredPowerPointLoader(path, mode="elements").load()


def _load_html(path: str) -> list[Document]:
    return UnstructuredHTMLLoader(path).load()


def _load_epub(path: str) -> list[Document]:
    return UnstructuredEPubLoader(path, mode="elements").load()


LoaderFn = Callable[[str], list[Document]]

FILE_LOADERS: dict[str, LoaderFn] = {
    # Documents texte
    ".txt": _load_txt,
    ".md": _load_markdown,
    ".html": _load_html,
    ".htm": _load_html,
    ".epub": _load_epub,
    # PDF
    ".pdf": _load_pdf,
    # Office — Word
    ".docx": _load_docx,
    ".doc": _load_docx,
    # Office — Excel
    ".xlsx": _load_excel,
    ".xls": _load_excel,
    # Office — PowerPoint
    ".pptx": _load_pptx,
    ".ppt": _load_pptx,
    # Données tabulaires
    ".csv": _load_csv,
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(FILE_LOADERS.keys())


class SourceType(Enum):
    FILE = auto()
    URL = auto()
    YOUTUBE = auto()
    AUDIO = auto()
    IMAGE = auto()
    TEXT = auto()


@dataclass
class LoadResult:
    documents: list[Document]
    source: str
    source_type: SourceType
    error: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.documents)


# Extensions par catégorie

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
YT_PATTERNS = [
    r"youtube\.com/watch",
    r"youtu\.be/",
    r"youtube\.com/shorts/",
]


def _load_file(path: str) -> list[Document]:
    ext = pathlib.Path(path).suffix.lower()
    if ext not in FILE_LOADERS:
        supported = ", ".join(sorted(FILE_LOADERS))
        raise ValueError(f"Extension '{ext}' non supportée. Formats : {supported}")
    return FILE_LOADERS[ext](path)


# URL web


def _load_url(url: str) -> list[Document]:
    docs = WebBaseLoader(
        web_paths=[url],
        requests_kwargs={"timeout": 20},
    ).load()
    for doc in docs:
        doc.page_content = re.sub(r"\n{3,}", "\n\n", doc.page_content).strip()
        doc.metadata["url"] = url
    return docs


# YouTube


def _extract_yt_id(url: str) -> str | None:
    for pat in [
        r"[?&]v=([a-zA-Z0-9_-]{11})",
        r"youtu\.be/([a-zA-Z0-9_-]{11})",
        r"shorts/([a-zA-Z0-9_-]{11})",
    ]:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _load_youtube(url: str) -> list[Document]:

    video_id = _extract_yt_id(url)
    if not video_id:
        raise ValueError(f"ID vidéo introuvable dans : {url}")

    try:
        docs = YoutubeLoader(
            video_id=video_id,
            language=["fr", "en"],
            translation="fr",
            add_video_info=True,
        ).load()
    except Exception as exc:
        raise ValueError(f"Transcript indisponible : {exc}") from exc

    for doc in docs:
        doc.metadata.update({"source_type": "youtube", "url": url})
    return docs


# Audio → Groq Whisper


def _load_audio(path: str) -> list[Document]:

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY manquant pour la transcription audio.")

    client = Groq(api_key=GROQ_API_KEY)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    logger.info("Transcription audio : %s (%.1f Mo)", pathlib.Path(path).name, size_mb)

    if size_mb > 25:
        return _transcribe_large_audio(client, path)

    with open(path, "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=f,
            response_format="verbose_json",
            language="fr",
        )

    text = result.text.strip()
    if not text:
        raise ValueError("Transcription vide — vérifiez la qualité audio.")

    return [
        Document(
            page_content=text,
            metadata={
                "source_file": pathlib.Path(path).name,
                "source_type": "audio",
                "duration_s": getattr(result, "duration", None),
                "language": getattr(result, "language", "fr"),
            },
        )
    ]


def _transcribe_large_audio(client, path: str) -> list[Document]:
    """Segmente les fichiers > 25 Mo avec pydub avant transcription."""

    if AudioSegment is None:
        raise ValueError(
            "Transcription audio >25 Mo indisponible: pydub/audioop manquant. "
            "Utilise Python <= 3.12 ou installe une alternative compatible."
        )

    ext = pathlib.Path(path).suffix.lower().lstrip(".")
    audio = AudioSegment.from_file(path, format=ext)
    chunk_ms = 10 * 60 * 1000  # 10 minutes par segment

    parts: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for idx, start in enumerate(range(0, len(audio), chunk_ms)):
            chunk_path = os.path.join(tmp, f"chunk_{idx:03d}.mp3")
            audio[start : start + chunk_ms].export(chunk_path, format="mp3")
            with open(chunk_path, "rb") as f:
                parts.append(
                    client.audio.transcriptions.create(
                        model="whisper-large-v3",
                        file=f,
                        response_format="text",
                    ).strip()
                )

    return [
        Document(
            page_content="\n\n".join(parts),
            metadata={
                "source_file": pathlib.Path(path).name,
                "source_type": "audio_segmented",
                "segments": len(parts),
            },
        )
    ]


# Image → vision LLM

_MEDIA_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
}


def _load_image(path: str) -> list[Document]:

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY manquant pour l'analyse d'image.")

    with open(path, "rb") as f:
        b64 = base64.standard_b64encode(f.read()).decode()

    ext = pathlib.Path(path).suffix.lower().lstrip(".")
    media_type = _MEDIA_TYPES.get(ext, "image/png")

    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{b64}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Décris en détail le contenu de cette image en français. "
                            "Si elle contient du texte (document, tableau, schéma, "
                            "screenshot), retranscris-le intégralement. "
                            "Si c'est une photo ou illustration, décris précisément "
                            "ce qu'elle montre."
                        ),
                    },
                ],
            }
        ],
        max_tokens=2048,
    )

    description = (response.choices[0].message.content or "").strip()
    logger.info(
        "Image analysée : %s → %d caractères", pathlib.Path(path).name, len(description)
    )

    return [
        Document(
            page_content=description,
            metadata={
                "source_file": pathlib.Path(path).name,
                "source_type": "image",
                "media_type": media_type,
            },
        )
    ]


#  Texte brut


def _load_raw_text(text: str, label: str = "texte_direct") -> list[Document]:
    if not text or not text.strip():
        raise ValueError("Le texte fourni est vide.")
    return [
        Document(
            page_content=text.strip(),
            metadata={"source_file": label, "source_type": "raw_text"},
        )
    ]


# Détection automatique


def _detect_type(source: str) -> SourceType:
    s = source.strip()
    if any(re.search(p, s) for p in YT_PATTERNS):
        return SourceType.YOUTUBE
    if s.startswith(("http://", "https://")):
        return SourceType.URL
    ext = pathlib.Path(s).suffix.lower()
    if ext in AUDIO_EXT:
        return SourceType.AUDIO
    if ext in IMAGE_EXT:
        return SourceType.IMAGE
    if ext in FILE_LOADERS:
        return SourceType.FILE
    # Texte brut : long et multi-lignes
    if len(s) > 80 and "\n" in s:
        return SourceType.TEXT
    return SourceType.FILE


def _resolve(source: object) -> str:
    if isinstance(source, (str, pathlib.Path)):
        return str(source)

    name_attr = getattr(source, "name", None)
    if isinstance(name_attr, (str, pathlib.Path)):
        return str(name_attr)

    file_attr = getattr(source, "file", None)
    file_name = getattr(file_attr, "name", None)
    if isinstance(file_name, (str, pathlib.Path)):
        return str(file_name)

    return ""


# API publique


def load_source(
    source: str | object,
    source_type: SourceType | None = None,
    label: str = "source",
) -> LoadResult:
    """
    Point d'entrée unique : charge n'importe quelle source GriotAI.

    Args:
        source:      Chemin, URL, texte brut ou objet Gradio File.
        source_type: Forcer le type (évite la détection automatique).
        label:       Nom affiché pour les sources texte brut.

    Returns:
        LoadResult — jamais d'exception levée vers l'appelant.
    """
    raw = _resolve(source) if not isinstance(source, str) else str(source)
    stype = source_type or _detect_type(raw)

    logger.info("load_source → type=%s  src=%s", stype.name, raw[:70])

    try:
        if stype == SourceType.YOUTUBE:
            docs = _load_youtube(raw)
        elif stype == SourceType.URL:
            docs = _load_url(raw)
        elif stype == SourceType.AUDIO:
            docs = _load_audio(raw)
        elif stype == SourceType.IMAGE:
            docs = _load_image(raw)
        elif stype == SourceType.TEXT:
            text = raw if isinstance(source, str) else label
            docs = _load_raw_text(text, label)
        else:  # FILE
            if not raw:
                raise ValueError("Chemin vide ou non résolu.")
            if not pathlib.Path(raw).exists():
                raise FileNotFoundError(f"Fichier introuvable : {raw}")
            docs = _load_file(raw)

        # Metadata commune
        name = pathlib.Path(raw).name if raw and not raw.startswith("http") else raw
        for doc in docs:
            doc.metadata.setdefault("source_file", name)
            doc.metadata.setdefault("source_type", stype.name.lower())

        logger.info("✓ %d doc(s) chargé(s) depuis %s", len(docs), name)
        return LoadResult(documents=docs, source=raw, source_type=stype)

    except Exception as exc:
        logger.error("Échec [%s] %s : %s", stype.name, raw[:60], exc, exc_info=True)
        return LoadResult(documents=[], source=raw, source_type=stype, error=str(exc))


def load_many(
    sources: list[str | object],
    source_type: SourceType | None = None,
) -> tuple[list[Document], list[str]]:
    """
    Charge plusieurs sources en un appel. Retourne (docs, erreurs).
    """
    all_docs: list[Document] = []
    errors: list[str] = []
    # API publique

    for src in sources:
        result = load_source(src, source_type=source_type)
        if result.ok:
            all_docs.extend(result.documents)
        else:
            errors.append(
                f"[{result.source_type.name}] {result.source} → {result.error}"
            )

    logger.info(
        "load_many : %d source(s) → %d doc(s) | %d erreur(s)",
        len(sources),
        len(all_docs),
        len(errors),
    )
    return all_docs, errors
