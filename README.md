# Traditional RAG Agent

This repository contains a conversational retrieval-augmented generation (RAG) assistant named `RAGAgent`. It searches technical or course PDFs and answers questions using retrieved passages.

## Projects

### RAGAgent

The assistant combines PDF text extraction, chunking, OpenAI embeddings, a local Chroma vector database, conversation-aware query rewriting, passage reranking, and persistent conversation history. It can also evaluate supported arithmetic expressions with a restricted calculator.

The current configuration was developed and manually evaluated with an electrodynamics textbook. The document itself is not included; users can adapt the project to a different technical or academic PDF by updating the source-specific settings described below.

## Run locally

### Requirements

- Python 3.14 (used during development)
- An OpenAI API key with API access enabled
- A text-based PDF that you are authorized to use

Scanned PDFs without selectable text require OCR before ingestion; OCR is not included in this project.

### 1. Clone the repository and enter the project directory

```bash
git clone https://github.com/dmrkya/traditional-rag-agent.git traditional-rag-agent
cd traditional-rag-agent/RAGAgent
```

### 2. Create and activate a virtual environment

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the Python packages

```bash
python -m pip install --upgrade pip
python -m pip install python-dotenv langchain langchain-openai langchain-chroma langgraph langgraph-checkpoint-sqlite PyMuPDF
```

### 4. Configure the OpenAI API key

Create a `.env` file inside `RAGAgent`:

```text
OPENAI_API_KEY=your_openai_api_key
```

Keep this file private. It is excluded by `.gitignore`; never commit or share your API key.

### 5. Add a PDF and configure the source

Place your PDF in the `RAGAgent` directory. Before ingestion, update the source-specific settings to match your document:

- In `ingest.py`, change the filename passed to `pymupdf.open(...)` and the source metadata.
- In `main.py`, update the vector-store collection name and the assistant's subject instructions.
- Review the current table-of-contents/index page exclusions and printed-page mapping. These were configured for the development PDF; use appropriate values for your document, or cite PDF page numbers directly.
- Update the calculator's constants and allowed functions if your subject requires different calculations.

The current code converts PDF page numbers to printed page numbers using a fixed offset. That offset is document-specific and must be changed or removed for another PDF.

### 6. Build the local vector database

Run ingestion from the `RAGAgent` directory:

```bash
python ingest.py
```

This extracts text from the PDF, splits it into chunks, creates embeddings, and stores them in `chroma_db`. Run ingestion before starting the assistant. If you replace the document or change chunking settings, delete the generated `chroma_db` directory and run `ingest.py` again.

### 7. Start the assistant

```bash
python main.py
```

The current configuration uses OpenAI chat and embedding models. Query rewriting, reranking, embeddings, and answer generation make OpenAI API calls, which may incur charges. Although the PDF and Chroma database are stored locally, questions and retrieved text passages are sent to the configured API provider. Do not use confidential material unless you are authorized to send it to that service.

## Conversation commands

- `/new` starts a separate conversation with its own thread ID.
- `/use <thread_id>` resumes a saved conversation.
- `/thread` displays the current thread ID.
- `/help` lists the available commands.
- `exit` or `quit` ends the program.

Conversation history is stored locally in `griffiths_memory.sqlite` and is excluded from Git.

## Manual checks

After ingestion, try these checks with questions relevant to your chosen PDF:

1. Ask a question whose answer is clearly present in the document and check the cited page in the PDF.
2. Ask a follow-up question in the same thread to check that recent conversation context helps retrieval.
3. Ask about a topic not covered by the document and check that the assistant says the passages do not provide enough information.
4. Start a new thread with `/new` and confirm that it does not use the previous thread's history.

## Local files excluded from Git

The repository's `.gitignore` excludes `.env` files, virtual environments, PDFs, the generated Chroma database, SQLite conversation history, IDE settings, operating-system files, and logs. Users supply their own PDF and generate the local database and conversation history on their machine.
