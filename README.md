# Financial Reports RAG Assistant

This project is a Retrieval-Augmented Generation (RAG) assistant for answering
natural-language financial questions from indexed company filings and reports.
It uses LangChain, OpenAI models, FAISS, and Streamlit.

## What It Does

- Loads SEC filing/report HTML files from `data/`
- Splits filings into overlapping text chunks
- Embeds chunks with OpenAI embeddings
- Stores and loads a local FAISS vector index
- Answers finance questions using retrieved filing evidence
- Supports query rewriting for better retrieval
- Supports optional LLM-based reranking of retrieved passages
- Shows retrieval details and source file references
- Includes optional RAG triad evaluation metrics
- Adds basic reliability checks and guardrails

## Project Structure

```text
.
├── app.py                  # Streamlit chat app and RAG orchestration
├── ingest.py               # Loads HTML filings, chunks, embeds, and builds FAISS index
├── retrieval.py            # Query rewriting, vector retrieval, and optional reranking
├── evaluation.py           # RAG triad evaluation: context relevance, groundedness, answer relevance
├── guardrails.py           # Input validation, prompt-injection checks, context safety helpers
├── requirements.txt        # Python dependencies
├── data/                   # Source HTML financial filings/reports
└── finance_faiss_index/    # Persisted FAISS index files
```

## Source Code Overview

### `ingest.py`

Builds the vector database.

Main steps:

1. Loads environment variables from `.env`
2. Reads `.htm` files from the `data/` folder
3. Uses `UnstructuredHTMLLoader` to extract text
4. Splits documents with `RecursiveCharacterTextSplitter`
5. Creates embeddings using `text-embedding-3-small`
6. Saves a FAISS index to `finance_faiss_index/`

Run this file whenever you add, remove, or significantly change documents in
`data/`.

### `app.py`

Runs the Streamlit chat interface.

It loads the FAISS index, accepts user questions, retrieves relevant chunks,
generates grounded answers, and displays retrieval details. The sidebar includes
controls for query rewriting, reranking, number of retrieved passages, and RAG
triad evaluation.

### `retrieval.py`

Improves retrieval quality.

Features:

- Rewrites user questions into better search queries
- Retrieves a larger candidate pool from FAISS
- Optionally reranks candidates using the LLM
- Returns the final selected documents for answer generation

### `evaluation.py`

Provides an optional RAG triad evaluation framework.

Metrics:

- `context_relevance`: whether retrieved passages are relevant to the question
- `groundedness`: whether the answer is supported by retrieved context
- `answer_relevance`: whether the answer directly addresses the question

Scores are returned from 1 to 5 with short reasons.

### `guardrails.py`

Adds basic reliability and safety behavior.

Features:

- Rejects empty or overly long questions
- Blocks obvious prompt-injection style requests
- Keeps questions focused on finance and filings
- Checks that retrieval returned usable context
- Builds a capped, source-labeled context for the LLM

## Requirements

- Python 3.10+
- OpenAI API key
- Local financial filing/report HTML files in `data/`

Install dependencies:

```bash
pip install -r requirements.txt
```

If you are using the existing virtual environment:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment Setup

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

The project uses:

- Embedding model: `text-embedding-3-small`
- Chat model: `gpt-4o-mini`

These are configured in `app.py` and `ingest.py`.

## Build or Rebuild the FAISS Index

Make sure your source `.htm` files are inside `data/`, then run:

```bash
python ingest.py
```

This creates or updates:

```text
finance_faiss_index/index.faiss
finance_faiss_index/index.pkl
```

## Run the App

Start the Streamlit app:

```bash
streamlit run app.py
```

Or, with the local virtual environment:

```bash
.venv/bin/streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal, usually:

```text
http://localhost:8501
```

## App Controls

In the sidebar:

- `Rewrite query`: rewrites the user question before vector search
- `Rerank retrieved passages`: reranks retrieved candidates with the LLM
- `Final passages`: controls how many chunks are passed into the final answer
- `Candidate passages`: controls how many chunks are retrieved before reranking
- `Evaluate RAG triad`: runs optional answer-quality scoring

Reranking and evaluation improve quality visibility, but they add extra LLM
calls and may increase latency/cost.

## Typical Workflow

1. Add financial filings or reports to `data/`
2. Rebuild the index:

```bash
python ingest.py
```

3. Run the assistant:

```bash
streamlit run app.py
```

4. Ask finance questions in the chat UI
5. Review retrieval details and optional RAG triad scores

## Notes

- The FAISS index is loaded locally from `finance_faiss_index/`.
- Source citations currently display the source file path for each retrieved
  passage.
- The app uses `allow_dangerous_deserialization=True` when loading the local
  FAISS index. Only load indexes you created or trust.
- RAG triad scores are LLM-based helper metrics, not a substitute for a formal
  golden-dataset evaluation suite.
