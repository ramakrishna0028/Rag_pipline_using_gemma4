from utils import load_documents, split_documents
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DB_PATH = "db/"

def main():
    print("📥 Starting ingestion...")

    docs = load_documents()
    chunks = split_documents(docs)

    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = Chroma.from_documents(
        chunks,
        embedding,
        persist_directory=DB_PATH
    )

    # In modern Chroma, persistence is automatic
    # db.persist()

    print("✅ Ingestion complete. DB stored in /db")

if __name__ == "__main__":
    main()