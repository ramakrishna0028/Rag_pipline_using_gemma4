from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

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
    llm = OllamaLLM(model="gemma4:e4b")

    # Define prompt template
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, just say that you don't know. "
        "Use three sentences maximum and keep the answer concise."
        "\n\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    # Create chains
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    while True:
        query = input("\n❓ Ask: ")

        if query.lower() == "exit":
            break

        # In modern LangChain, invoke() is preferred over run()
        response = rag_chain.invoke({"input": query})
        
        print("\n💡 Answer:\n", response["answer"])


if __name__ == "__main__":
    main()