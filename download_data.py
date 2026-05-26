

from dotenv import load_dotenv
load_dotenv()
import os
from typing import Any,Dict,List
from langchain_core.documents import Document
import os
import time
import requests
from bs4 import BeautifulSoup
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# QDRANT VDBS
QDRANT_URL      = os.getenv("QDRANT_URL", "").rstrip("/")
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "paulgraham_docs"  
CHUNK_SIZE        = 800
CHUNK_OVERLAP     = 100


os.makedirs("data", exist_ok=True)
ESSAYS = {
    "do_things_that_dont_scale": "http://paulgraham.com/ds.html",
    "how_to_get_startup_ideas":  "http://paulgraham.com/startupideas.html",
    "keep_your_identity_small":  "http://paulgraham.com/identity.html",
}


def scrape_essay(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")

    # Paul Graham's site uses <table> layout — extract all meaningful text blocks
    paragraphs = soup.find_all(["p", "font"])
    text = "\n\n".join(
        p.get_text(separator=" ", strip=True)
        for p in paragraphs
        if len(p.get_text(strip=True)) > 50
    )
    return text


def download_all_essays() -> list[str]:
    saved_paths = []

    for filename, url in ESSAYS.items():
        filepath = os.path.join('data', f"{filename}.txt")

        try:
            text = scrape_essay(url)

            if len(text) < 200:
                print(f"  WARNING: Very short content ({len(text)} chars) — skipping")
                continue

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(text)

            print(f"  Saved → {filepath} ({len(text)} chars)")
            saved_paths.append(filepath)

        except Exception as e:
            print(f"  ERROR: {e}")

        time.sleep(1)  

    return saved_paths


def load_with_langchain(paths: list[str]) -> list[Document]:
    documents = []

    for path in paths:
        try:
            loader = TextLoader(path, encoding="utf-8")
            docs = loader.load()

            #  metadata storing
            for doc in docs:
                doc.metadata["filename"] = os.path.basename(path)
                doc.metadata["char_count"] = len(doc.page_content)
                doc.metadata["word_count"] = len(doc.page_content.split())

            documents.extend(docs)
            print(f"  LangChain loaded: {os.path.basename(path)} "
                  f"| {docs[0].metadata['word_count']} words")

        except Exception as e:
            print(f"  ERROR loading {path}: {e}")

    return documents


def print_summary(documents: list[Document]):
    print("\n" + "="*50)
    print("downloaded data summary in simple terms")
    print("="*50)
    total_words = sum(d.metadata["word_count"] for d in documents)
    total_chars = sum(d.metadata["char_count"] for d in documents)

    for doc in documents:
        print(f"  {doc.metadata['filename']:<40} "
              f"{doc.metadata['word_count']:>6} words  "
              f"{doc.metadata['char_count']:>7} chars")

    print(f"  {'TOTAL':<40} {total_words} words  {total_chars} chars")
    print('saved')



def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Recursive character chunking — fast, deterministic, citation-friendly.
    Each chunk gets:  chunk_id  with - paulgraham_ds_chunk_003)
                      source_label (filename stem)
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],   )

    chunks = splitter.split_documents(documents)

   
    source_counters: dict[str, int] = {}
    for chunk in chunks:
        fname = chunk.metadata.get("filename", "unknown")
        stem  = fname.replace(".txt", "")                   
        short = "".join(w[0] for w in stem.split("_"))      # abbreviate → dttds
        idx   = source_counters.get(short, 0)
        chunk.metadata["chunk_id"]     = f"paulgraham_{short}_chunk_{idx:03d}"
        chunk.metadata["source_label"] = stem
        source_counters[short]         = idx + 1

    print(f"\nChunking processing is done: {len(documents)} docs → {len(chunks)} chunks")
    return chunks


def push_to_qdrant(chunks: list[Document]) -> QdrantVectorStore:
    """
    Embeds chunks with mistral-embed and upserts into Qdrant cloud.
    Creates the collection if it doesn't exist yet.
    """
    embeddings = MistralAIEmbeddings(model="mistral-embed")

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
            # mistral-embed outputs 1024-dim vectors
        )
        print(f"Created Qdrant collection: '{COLLECTION_NAME}'")
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists — upserting")

    # Batch upsert (Qdrant recommends ≤ 100 per call)
    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        QdrantVectorStore.from_documents(
            documents=batch,
            embedding=embeddings,
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            collection_name=COLLECTION_NAME,
            # force_recreate=False,   # wont wipe the existing vectors
        )
        print(f"  Upserted batch {i//batch_size + 1} / {-(-len(chunks)//batch_size)}")

    print(f"\nQdrant push complete — {len(chunks)} chunks in '{COLLECTION_NAME}'")

    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )



if __name__ == "__main__":
    saved_paths = download_all_essays()
    documents   = load_with_langchain(saved_paths)
    print_summary(documents)

    chunks      = chunk_documents(documents)
    vector_store = push_to_qdrant(chunks)

    


