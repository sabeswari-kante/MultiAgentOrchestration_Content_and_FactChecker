from dotenv import load_dotenv
load_dotenv()
import os
from qdrant_client import QdrantClient

from qdrant_client.models import Distance, VectorParams

COLLECTION_NAME = 'langcahin_docs'
EMBEDDING_DIM = 1024
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

def qdrant_client_init():
    return QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY)

client = qdrant_client_init()

if client.collection_exists(COLLECTION_NAME):
    client.delete_collection(COLLECTION_NAME)
    print("✓ Old collection deleted")

