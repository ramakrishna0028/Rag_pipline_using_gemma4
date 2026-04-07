# 🤖 Gemma 4 RAG System

A premium Retrieval-Augmented Generation (RAG) system built with **Google Gemma 4**, **LangChain 1.2**, and **ChromaDB**. This system allows you to ingest PDF and Text documents and ask detailed questions using state-of-the-art local LLMs.

---

## ✨ Features

- **Local Execution**: Runs entirely on your machine via Ollama.
- **Modern Architecture**: Uses LangChain 1.2 modular patterns and `create_retrieval_chain`.
- **High Performance**: Optimized with Gemma 4 (Effective 4B) for advanced reasoning at low latency.
- **Multimodal Support**: Ready for PDF and Text document ingestion.
- **Transparent Retrieval**: Uses `all-MiniLM-L6-v2` embeddings for accurate semantic search.

---

## 🚀 Getting Started

### 1. Prerequisites
- **Ollama**: [Download Ollama](https://ollama.com/download) (Version 0.20.0+ recommended).
- **Python**: Version 3.10 or higher.

### 2. Setup Environment
Clone the repository and initialize the virtual environment:
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r req.txt
```

### 3. Prepare Data
Place your PDF or Text files in the `data/` directory.

### 4. Pull the Model
```bash
ollama pull gemma4:e4b
```

---

## 🛠️ Usage

### Step 1: Ingestion
Process your documents and create the vector database:
```bash
python ingestion.py
```
*This will create a `db/` folder containing the indexed vectors.*

### Step 2: Querying
Start the interactive chat interface:
```bash
python query.py
```
Ask questions like: *"What is the revenue in 2024?"* or *"Summarize the key findings."*

---

## 🏗️ Technology Stack

| Component | Technology |
| :--- | :--- |
| **LLM** | Google Gemma 4 (e4b) via Ollama |
| **Framework** | LangChain 1.2 (Community, Classic, Ollama) |
| **Vector DB** | ChromaDB |
| **Embeddings** | HuggingFace (all-MiniLM-L6-v2) |
| **Data Handling** | PyPDF, RecursiveCharacterTextSplitter |

---

## 📝 Configuration

- **Chunk Size**: 500 characters
- **Overlap**: 50 characters
- **Search Top K**: 3 chunks

---

## ⚖️ License
MIT License. Feel free to use and modify!
