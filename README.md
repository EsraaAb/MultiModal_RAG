# Multimodal RAG System

A production-ready **Multimodal RAG (Retrieval-Augmented Generation)** system that extracts and processes text, tables, and images from PDFs. Built with Unstructured.io, LangChain, ChromaDB, and Claude Haiku 4.5.


## Features

- **PDF Ingestion** – Extracts text, tables, and images from PDFs
- **AI-Powered Summaries** – Creates searchable descriptions of mixed content
- **Multimodal Search** – Search across text, tables, and images
- **Conversational Q&A** – Ask questions about your documents
- **Source Citations** – Shows where answers came from
- **Gradio UI** – Easy-to-use web interface
- **Local & Private** – Runs on your machine with Ollama embeddings


## Quick Start

### 1. Clone the repository
- git clone https://github.com/EsraaAb/MultiModal_RAG.git
- cd multimodal-rag


### 2. Create virtual environment
- python -m venv venv
- source venv/bin/activate  # On Windows: venv\Scripts\activate


### 3. Install dependencies
- pip install -r requirements.txt


### 4. Install system dependencies
#### Ubuntu/Debian
- sudo apt-get install poppler-utils tesseract-ocr libmagic-dev

#### macOS
- brew install poppler tesseract libmagic

#### Windows: Download from official websites


### 5. Set up environment variables
- Create .env file and add your API key

### 6. Run the app
- python app.py
- Open http://127.0.0.1:7860 in your browser



## Technologies
1) PDF Processing:Unstructured.io
2) Vector Database:ChromaDB
3) Embeddings:Ollama (nomic-embed-text)
4) LLM:Claude Haiku 4.5 (via NaraRouter)
5) Framework:LangChain
6) UI:Gradio