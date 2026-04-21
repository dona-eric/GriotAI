from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownTextSplitter
from core.config import setup_loggerger, CHUNK_OVERLAP, CHUNK_SIZE
from typing import List
from langchain_core.documents import Document
import pathlib


loggerger = setup_loggerger()
# ============= TEXT SPLITTING AND INDEXATION =============

def _split_document_recursive() -> RecursiveCharacterTextSplitter:

    spliter_recursive = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap= CHUNK_OVERLAP,
        keep_separator=True
    )

    return spliter_recursive

def _markdown_document_splitter() -> MarkdownTextSplitter:

    markdown_splitter = MarkdownTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap= CHUNK_OVERLAP
    )

    return  markdown_splitter

def _pick_splitter(documents: List[Document]):

    """
    Choisit le splitter selon l'extension du premier document.
    Retourne toujours une instance initialisée (pas une référence de fonction).
    """
    if not documents:
        return _split_document_recursive()
 
    source = documents[0].metadata.get("source_file", "")
    ext = pathlib.Path(source).suffix.lower()
    return _markdown_document_splitter() if ext == ".md" else _split_document_recursive()

def split_documents(
        documents: List[Document]
        ) -> List[Document]:

    """
    Découpe une liste de Documents en chunks prêts pour l'indexation.
 
    La metadata de chaque chunk conserve les champs du document parent
    (source_file, page, etc.) plus un champ `chunk_index`.
 
    Args:
        documents: Documents LangChain à découper.
        strategy:  Stratégie de découpage (DEFAULT ou MARKDOWN).
 
    Returns:
        Liste de chunks LangChain.
    """

    splitter = _pick_splitter(documents)
 
    try:
        
        chunks = splitter.split_documents(documents)
    except Exception:
        loggerger.error("Erreur lors du découpage des documents.", exc_info=True)
        raise
 
    # Numérotation des chunks par fichier source
    counters: dict[str, int] = {}
    for chunk in chunks:
        src = chunk.metadata.get("source_file", "unknown")
        counters[src] = counters.get(src, 0) + 1
        chunk.metadata["chunk_index"] = counters[src]
 
    loggerger.info(
        "%d document(s) → %d chunks  (size=%d  overlap=%d)",
        len(documents), len(chunks), CHUNK_SIZE, CHUNK_OVERLAP,
    )
 
    return chunks
 