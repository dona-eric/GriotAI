"""
Configuration centrale des variables d'environnement et du logging.
Compatibilité rétro assurée sur les alias de variables.
"""

from __future__ import annotations

import logging
import os
import pathlib
from logging.handlers import RotatingFileHandler
from typing import Iterable

import dotenv


def _load_env_files() -> None:
    """
    Charge les .env dans l'ordre :
    1) racine projet (.env) prioritaire
    2) fallback core/.env
    """
    core_dir = pathlib.Path(__file__).resolve().parent
    project_root = core_dir.parent

    root_env = project_root / ".env"
    core_env = core_dir / ".env"

    if root_env.exists():
        dotenv.load_dotenv(root_env, override=False)

    if core_env.exists():
        dotenv.load_dotenv(core_env, override=False)


def _get_env(aliases: Iterable[str], default: str = "") -> str:
    """
    Retourne la première variable d'environnement non vide trouvée.
    """
    for key in aliases:
        value = os.getenv(key)
        if value is not None and str(value).strip() != "":
            return value
    return default


_load_env_files()

# =========================
# SETTINGS
# =========================
MODELS: list[str] = []

CHUNK_SIZE = 500
CHUNK_OVERLAP = 1000

# API keys / endpoints (avec compatibilité rétro)
GROQ_API_KEY: str = _get_env(("GROQ_API_KEY", "GRQ_API_KEY"), "")
OPENAI_API_KEY: str = _get_env(("OPENAI_API_KEY", "OPENAPI_API_KEY"), "")
OPENAI_API_URL: str = _get_env(("OPENAI_API_URL",), "")

QDRANT_API_KEY: str = _get_env(("QDRANT_API_KEY",), "")
QDRANT_CLOUD_URL: str = _get_env(("ENDPOINT_URL", "QDRANT_CLOUD_URL"), "")
COLLECTION_NAME: str = _get_env(("COLLECTION_NAME", "collection_name"), "")

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# =========================
# LOGGING CONFIG
# =========================
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "app.log")
os.makedirs(LOG_DIR, exist_ok=True)


def setup_logger(name: str = "logs_dev") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Évite la duplication des handlers
    if logger.hasHandlers():
        return logger

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
