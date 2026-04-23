from __future__ import annotations

import os
import uuid
from typing import Annotated, Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile

from core.config import setup_logger
from src.rag.agent_graph import graph as agent_graph
from src.tools.summarizer.state import AgentState

logger = setup_logger("api")
app = FastAPI(title="GriotAI Agent API")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _clean_values(values: list[str] | None) -> list[str]:
    if not values:
        return []
    return [v.strip() for v in values if isinstance(v, str) and v.strip()]


@app.post("/test-upload")
async def test_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    filenames = [f.filename for f in files if f and f.filename]
    return {"filenames": filenames, "count": len(filenames)}


@app.post("/resume")
async def start_summarization(
    background_tasks: BackgroundTasks,
    files: Annotated[
        list[UploadFile],
        File(description="Fichiers à résumer (ajoute plusieurs fichiers si besoin)"),
    ] = [],
    urls: Annotated[
        list[str],
        Form(description="URLs optionnelles à analyser"),
    ] = [],
    texts: Annotated[
        list[str],
        Form(description="Textes bruts optionnels à résumer"),
    ] = [],
) -> dict[str, Any]:
    request_id = str(uuid.uuid4())[:8]

    saved_file_paths: list[str] = []
    source_ids: list[dict[str, str]] = []

    # 1 Sauvegarde locale des fichiers uploadés
    for uploaded in files or []:
        if not uploaded or not uploaded.filename:
            continue

        file_id = str(uuid.uuid4())[:8]
        safe_name = os.path.basename(uploaded.filename)
        save_path = os.path.join(UPLOAD_DIR, f"{file_id}_{safe_name}")

        content = await uploaded.read()
        with open(save_path, "wb") as buffer:
            buffer.write(content)

        saved_file_paths.append(save_path)
        source_ids.append({"id": file_id, "type": "file", "value": safe_name})

    # 2) Sources textuelles / web
    clean_urls = _clean_values(urls)
    clean_texts = _clean_values(texts)

    for i, url in enumerate(clean_urls, start=1):
        source_ids.append({"id": f"url_{i}", "type": "url", "value": url[:120]})

    for i, text in enumerate(clean_texts, start=1):
        source_ids.append({"id": f"text_{i}", "type": "text", "value": text[:120]})

    input_sources = [*saved_file_paths, *clean_urls, *clean_texts]

    if not input_sources:
        raise HTTPException(
            status_code=400,
            detail="Aucune source fournie. Envoie au moins un fichier, une URL ou un texte.",
        )

    # 3) État initial LangGraph
    initial_state: AgentState = {
        "input_sources": input_sources,
        "input_files": saved_file_paths,  # compat rétro
        "extracted_data": [],
        "final_report": "",
        "export_path": "",
        "errors": [],
        "current_step": "start",
    }

    # 4) Traitement en arrière-plan
    background_tasks.add_task(run_agent_task, initial_state, request_id)

    return {
        "status": "processing",
        "message": "Sources reçues, traitement en cours.",
        "request_id": request_id,
        "source_count": len(input_sources),
        "file_count": len(saved_file_paths),
        "url_count": len(clean_urls),
        "text_count": len(clean_texts),
        "source_ids": source_ids,
    }


def run_agent_task(state: AgentState, request_id: str) -> None:
    """
    Exécution synchrone dans un worker thread FastAPI via BackgroundTasks.
    """
    try:
        result = agent_graph.invoke(state)
        logger.info(
            "[%s] traitement terminé | export=%s | erreurs=%d",
            request_id,
            result.get("export_path", ""),
            len(result.get("errors", []) or []),
        )
    except Exception as exc:
        logger.exception("[%s] Erreur agent: %s", request_id, exc)
