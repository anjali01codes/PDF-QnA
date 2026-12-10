# PDF Q&A Assistant — Local LLM Powered Document Intelligence

A locally running, AI-powered PDF Question Answering application built using **Qwen3-4B, LangChain, Hugging Face Transformers, and Streamlit**.

The application allows users to upload PDF documents and interact with their content through a conversational interface. It supports text-based PDFs as well as scanned documents using OCR.

## Key Features

- **Local LLM Inference:** Runs Qwen3-4B-Instruct-2507 locally using 4-bit NF4 quantization.
- **PDF Text Extraction:** Extracts document content using PyPDFLoader and PyMuPDF.
- **OCR Support:** Uses Tesseract OCR to extract text from scanned PDF pages.
- **Document Chunking:** Splits extracted text into manageable chunks with overlapping context.
- **Semantic Search:** Generates embeddings using the all-MiniLM-L6-v2 model.
- **Vector Retrieval:** Uses LangChain InMemoryVectorStore to retrieve relevant document chunks.
- **Intent Classification:** Classifies user requests into DOCUMENT, TRANSLATION, and GENERAL categories.
- **Conversational Interface:** Provides an interactive chat experience using Streamlit.
- **Privacy-focused Processing:** Runs the language model and embedding model locally without requiring a cloud LLM API.

## Architecture

The application follows a document-processing and retrieval-augmented generation (RAG) workflow.

```text
                User
                  |
                  v
          Streamlit Interface
                  |
                  v
             PDF Upload
                  |
                  v
          Document Processing
                  |
          +-------+-------+
          |               |
          v               v
     Text Extraction   OCR (if scanned)
          |               |
          +-------+-------+
                  |
                  v
          Text Chunking
                  |
                  v
          Embedding Generation
             MiniLM-L6-v2
                  |
                  v
          In-Memory Vector Store
                  |
                  v
            User Query
                  |
                  v
           Intent Detection
                  |
       +----------+----------+
       |          |          |
       v          v          v
    DOCUMENT  TRANSLATION  GENERAL
       |          |          |
       v          +-----+----+
   Similarity Search     |
       |                 |
       v                 v
   Retrieved Context   Qwen3-4B
       |                 |
       +--------+--------+
                |
                v
          Generated Answer
                |
                v
         Streamlit Chat UI
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM | Qwen3-4B-Instruct-2507 |
| Model Inference | Hugging Face Transformers |
| Quantization | BitsAndBytes (4-bit NF4) |
| Deep Learning | PyTorch |
| PDF Processing | PyMuPDF, PyPDF |
| OCR | Tesseract OCR, Pytesseract |
| Embeddings | all-MiniLM-L6-v2 |
| Orchestration | LangChain |
| Vector Store | InMemoryVectorStore |
| Data Validation | Pydantic |

## Project Structure

```text
PDF-QnA/
│
├── app.py
├── download_embedding.py
├── download_minilm.py
├── download_qwen.py
│
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
└── tests/
    └── (Project test scripts)
```

## Prerequisites

- Python 3.10 or compatible version.
- NVIDIA GPU recommended for local Qwen inference.
- CUDA-compatible PyTorch installation for GPU acceleration.
- Tesseract OCR installed on the system.
- Git installed.
- Downloaded local model directories:
  - Qwen3-4B-Instruct-2507
  - all-MiniLM-L6-v2

The Qwen model requires sufficient GPU memory or other supported device resources. Actual performance depends on available hardware.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/PDF-QnA.git
cd PDF-QnA
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**Note:** Install the appropriate CUDA-enabled PyTorch build separately if required by your GPU configuration. BitsAndBytes also requires a compatible environment.

### 4. Configure local model paths

Create a `.env` file in the project root using `.env.example` as a template.

Configure:

```env
QWEN_MODEL_PATH=C:/path/to/Qwen3-4B-Instruct-2507
EMBEDDING_MODEL_PATH=C:/path/to/all-MiniLM-L6-v2
```

Ensure both model directories are downloaded before running the application.

### 5. Install Tesseract OCR

Install Tesseract OCR and ensure its executable is available through your system PATH.

Verify:

```bash
tesseract --version
```

### 6. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## How It Works

1. Upload a PDF document through the Streamlit interface.
2. The application extracts text from each PDF page.
3. Pages with insufficient extracted text are processed using Tesseract OCR.
4. Extracted content is split into chunks with overlapping context.
5. MiniLM generates vector embeddings for the chunks.
6. Embeddings and document chunks are stored in an in-memory vector store.
7. The application classifies incoming queries into different intent categories.
8. Document-related queries retrieve relevant chunks through similarity search.
9. Qwen3 generates an answer using the retrieved document context.
10. Answers are displayed in the conversational interface.

## Current Limitations

- The vector store is maintained in memory and is rebuilt when a document is processed.
- The application processes one uploaded PDF at a time.
- Local model files must be downloaded separately.
- GPU acceleration and 4-bit quantization depend on compatible hardware and software.
- OCR extraction quality depends on the scanned document's image quality.
- Conversation history is maintained within the Streamlit session.

## Future Improvements

- Persistent vector database integration using ChromaDB or FAISS.
- Support for multiple PDF documents.
- Improved source citations and page-level references.
- Conversation memory across sessions.
- Retrieval evaluation and response-quality benchmarking.
- Deployment support using Docker.

## Author

Developed as a hands-on project exploring local LLM inference, document intelligence, OCR, semantic search, and Retrieval-Augmented Generation (RAG).