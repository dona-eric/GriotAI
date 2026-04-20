from qdrant_client import QdrantClient
from core.config import COLLECTION_NAME, QDRANT_CLOUD_URL, QDRANT_API_KEY, setup_logger
from qdrant_client.http.models import VectorParams, Distance

logger = setup_logger()


"""FONCTION FOR INITIALIZING THE CLIENT QDRANT"""

def connect_qdrant(api_key: str, api_url: str):
    """
        Qdrant stocke les vecteurs et leurs métadonnées associées dans des collections. 
        La création d'une collection nécessite la définition de paramètres vectoriels
        nous créons une collection utilisant BM25des vecteurs creux et all-minilm-l6-v2des vecteurs denses. 
        BM25 utilise la fréquence inverse de document (IDF) pour réduire le poids des termes communs présents 
        dans de nombreux documents, tout en augmentant l'importance des termes rares, plus discriminants pour la recherche
    
    """

    client = QdrantClient(
        api_key=api_key,
        url=api_url,
        timeout=30
    )

    # creation de la collection si ou non

    try:

        collection_exist = [c for c in client.get_collections().collections]

        if COLLECTION_NAME not in collection_exist:

            """create collection"""

            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=1024,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"{COLLECTION_NAME} created with successful")
        else:
            logger.error(f"Cette existe deja")
    
    except Exception as e:
        logger.error(f"Error the collection {COLLECTION_NAME} not created or existed")


if __name__=="__main__":
    connect_qdrant(
        api_key=QDRANT_API_KEY,
        api_url=QDRANT_CLOUD_URL
    )


