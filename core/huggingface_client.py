from core.config import setup_logger, EMBEDDING_MODEL_NAME
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()
logger = setup_logger()


def get_embedding_model():
    """
    Initialise le modèle d'embedding HuggingFace.

    MODEL_NAME: The models d'embeddings, create an list of huggingface
    Embedding model encodes sentences, paragraphs, and long
    and extract the text on images in documents.
    """

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={
            "device": "cpu"
            },
        encode_kwargs={
            "normalize_embeddings": False
            }
    )
    return embeddings