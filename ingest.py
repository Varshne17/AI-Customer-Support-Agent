"""Step 2-3: read PDFs, chunk with metadata, embed, store in ChromaDB."""
import glob, os
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB_DIR, COLLECTION = "chroma_db", "support_kb"
EMB = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(COLLECTION, embedding_function=EMB, metadata={"hnsw:space": "cosine"})

def main():
    client = chromadb.PersistentClient(path=DB_DIR)
    try: client.delete_collection(COLLECTION)
    except Exception: pass
    col = get_collection()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    ids, docs, metas = [], [], []
    for path in sorted(glob.glob("knowledge_base/*.pdf")):
        name = os.path.basename(path)
        for page_no, page in enumerate(PdfReader(path).pages, start=1):
            for i, chunk in enumerate(splitter.split_text(page.extract_text() or "")):
                ids.append(f"{name}-p{page_no}-{i}")
                docs.append(chunk)
                metas.append({"source": name, "page": page_no})
    col.add(ids=ids, documents=docs, metadatas=metas)
    print(f"Indexed {len(docs)} chunks from knowledge_base/")

if __name__ == "__main__":
    main()
