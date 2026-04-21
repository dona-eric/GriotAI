"""
    * Fichier de configuration des variables d'environement
    * config.py/
    * contient tous les variables d'environemment à couvrir tout le projet


"""
from __future__ import annotations
import os
import dotenv
import sys
import pathlib
import logging
from logging.handlers import RotatingFileHandler


""" chargement du fichier .env d'environement"""
dotenv.load_dotenv(pathlib.Path(__file__).parent / ".env")

""".env settings """
MODELS = [] #list of models 


CHUNK_SIZE=500
CHUNK_OVERLAP=1000
"""qdrant cloud and api openai key"""

GROQ_API_KEY: str=os.environ.get("GRQ_API_KEY", "")

QDRANT_API_KEY: str = os.environ.get('QDRANT_API_KEY')
QDRANT_CLOUD_URL: str =  os.environ.get("ENDPOINT_URL", "")
COLLECTION_NAME:str= os.environ.get("collection_name", "")

""" OPENAI KEY AND URL"""
OPEN_API_KEY: str = os.environ.get("OPEN_API_KEY", "")
OPEN_API_URL:str =os.environ.get("OPEN_API_URL", "")

""" EMBEDDING MODEL NAME"""
EMBEDDING_MODEL_NAME="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"









# =========================
#  LOGGING CONFIG
# =========================

LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "app.log")

os.makedirs(LOG_DIR, exist_ok=True)

def setup_logger(name: str = "logs_dev") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # éviter duplication des logs
    if logger.hasHandlers():
        return logger

    # Format des logs
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )

    #  Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # File handler avec rotation
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # ajouter handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
