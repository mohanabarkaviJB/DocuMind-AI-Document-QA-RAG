# DocuMind AI – Document Q&A Assistant Using RAG

## Project Overview
DocuMind AI is an AI-powered Document Question Answering Assistant built using Retrieval-Augmented Generation (RAG).

It allows users to ask questions about their documents and receive relevant answers based on the document content.

## Features
- Document-based question answering.
- Retrieval-Augmented Generation (RAG) pipeline.
- Document text extraction and chunking.
- Embedding generation using Ollama.
- Vector storage and similarity search using ChromaDB.
- Local LLM-based answer generation.
- Interactive chat interface using Streamlit.
- Source document references for answers.

## Technologies Used
- Python
- Streamlit
- Ollama
- ChromaDB
- Nomic Embed Text
- Llama 3.2 (1B)

## Project Structure

```text
Document_QA_RAG/
│
├── app.py
├── rag.py
├── embeddings.py
├── vector_store.py
├── requirements.txt
├── test_questions.md
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mohanabarkaviJB/DocuMind-AI-Document-QA-RAG.git
```

### 2. Navigate to the Project Folder

```bash
cd DocuMind-AI-Document-QA-RAG
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Install and Start Ollama Models

Install Ollama, then pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:1b
```

Ensure Ollama is running before starting the application.

### 7. Run the Application

```bash
streamlit run app.py
```

## How It Works

1. Documents are loaded and their text is extracted.
2. The extracted text is split into smaller chunks.
3. Embeddings are generated for the document chunks.
4. ChromaDB stores the embeddings and document chunks.
5. User questions are converted into embeddings.
6. Relevant document chunks are retrieved.
7. The local language model generates answers using the retrieved context.
8. Answers are displayed through the Streamlit interface with source references.

## Testing

The application was tested using a set of 15 questions covering document information retrieval, question answering, and handling unavailable information.

Test cases are available in `test_questions.md`.

## Project Objective

To develop a document-based question answering system that helps users retrieve information from documents using natural language questions.

## Author

**Mohana Barkavi J.B.**

B.Tech – Information Technology

