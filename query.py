from langchain_community.llms import Ollama
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA

DB_PATH = "db/"

def main():
    print("🤖 Gemma 4 RAG सिस्टम (type 'exit' to quit)\n")

    # Load embedding + DB
    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding
    )

    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Load LLM
    llm = Ollama(model="gemma:4")

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever
    )

    while True:
        query = input("\n❓ Ask: ")

        if query.lower() == "exit":
            break

        result = qa.run(query)
        print("\n💡 Answer:\n", result)


if __name__ == "__main__":
    main()