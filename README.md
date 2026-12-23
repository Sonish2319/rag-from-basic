# RAG From Basic

This repository is a learning journey from large language model fundamentals to a complete Retrieval-Augmented Generation (RAG) application. Each phase adds one more piece of the system, beginning with basic LLM inference and ending with a local RAG pipeline that retrieves relevant document chunks and generates grounded answers.

## Table of Contents

- [Learning Journey](#learning-journey)
- [Phase 01: LLM Fundamentals](#phase-01-llm-fundamentals)
- [Phase 02: RAG Components](#phase-02-rag-components)
- [Phase 03: Document Loading and Processing](#phase-03-document-loading-and-processing)
- [Phase 04: Complete RAG Pipeline](#phase-04-complete-rag-pipeline)
- [Running the Final Pipeline](#running-the-final-pipeline)
- [Repository Map](#repository-map)

## Learning Journey

| Phase | Focus | Main outcome |
|---|---|---|
| [Phase 01](#phase-01-llm-fundamentals) | LLM inference and prompting | Send prompts to a local Ollama model and inspect token/performance information |
| [Phase 02](#phase-02-rag-components) | Tokens, embeddings, similarity, indexing, and retrieval | Build a small vector store and retrieve semantically similar text |
| [Phase 03](#phase-03-document-loading-and-processing) | Document loading and chunking | Load TXT/PDF documents and split them into chunk documents |
| [Phase 04](#phase-04-complete-rag-pipeline) | Complete RAG application | Index documents, retrieve relevant chunks, assemble context, and answer with Ollama |

## Phase 01: LLM Fundamentals

Phase 01 introduces LLM inference, tokenization, generation settings, context windows, and the difference between context-augmented prompting and RAG.

- [LLM fundamentals theory](phase-01-llm-fundamentals/theory/theory_version_1.md)
- [Phase 01 mini-project entry point](phase-01-llm-fundamentals/mini-project/main.py)
- [LLM client](phase-01-llm-fundamentals/mini-project/llm_client.py)
- [Prompt manager](phase-01-llm-fundamentals/mini-project/prompt_manager.py)
- [Ollama connection experiment](phase-01-llm-fundamentals/mini-project/test_ollama.py)

The mini-project asks for a question, optionally adds predefined Python context, sends the prompt to `qwen3:4b` through Ollama, and reports token usage and generation duration.

## Phase 02: RAG Components

Phase 02 explores the core components used by RAG: tokenization, embeddings, vector spaces, similarity measures, vector databases, indexing, retrieval, context assembly, and LLM integration.

### Theory lessons

1. [RAG architecture](phase-02-rag-components/theory/lesson-01.md)
2. [RAG vs. fine-tuning vs. long context](phase-02-rag-components/theory/lesson-02.md)
3. [How Ollama works with Python](phase-02-rag-components/theory/lesson-03.md)
4. [Tokens, embeddings, and similarity](phase-02-rag-components/theory/lesson-04.md)
5. [Document loading and processing](phase-02-rag-components/theory/lesson-05.md)
6. [Vector databases](phase-02-rag-components/theory/lesson-06.md)
7. [Indexing and retrieval](phase-02-rag-components/theory/lesson-07.md)
8. [Retrieval, context assembly, and Ollama integration](phase-02-rag-components/theory/lesson-08.md)

### Experiments

- [Embedding experiment](phase-02-rag-components/experiments/embedding_experiment.py)
- [Token experiment](phase-02-rag-components/experiments/token_experiment.py)
- [Vector similarity experiment](phase-02-rag-components/experiments/vector_similarity.py)
- [Raw Ollama request experiment](phase-02-rag-components/experiments/ollama_raw_request.py)

### Mini-projects

The repository contains two small vector-store implementations:

- [Mini vector store entry point](phase-02-rag-components/mini-vector-store/main.py)
- [Mini vector store search](phase-02-rag-components/mini-vector-store/search.py)
- [Mini vector store implementation](phase-02-rag-components/mini-vector-store/vector_store.py)
- [Indexing and retrieval project](phase-02-rag-components/mini-project/indexing_retrieval/indexing.py)
- [Retrieval entry point](phase-02-rag-components/mini-project/indexing_retrieval/retrieval.py)
- [Indexing/retrieval vector store](phase-02-rag-components/mini-project/indexing_retrieval/vector_store.py)

These projects demonstrate embedding text, persisting vectors and metadata, and searching stored records using semantic similarity.

## Phase 03: Document Loading and Processing

Phase 03 focuses on turning source files into structured document objects and chunk documents.

- [Phase 03 example entry point](phase-03-document-loading-and-processing/main.py)
- [Document loader](phase-03-document-loading-and-processing/document_loader.py)
- [Chunking implementation](phase-03-document-loading-and-processing/chunker.py)
- [TXT sample document](phase-03-document-loading-and-processing/documents/leave-policy.txt)
- [PDF sample document](phase-03-document-loading-and-processing/documents/Sonish-Upadhyaya.pdf)

The example loads a text document, applies recursive character chunking with overlap, creates chunk documents with metadata, and prints the generated chunks.

## Phase 04: Complete RAG Pipeline

Phase 04 is the final and most complete project in this repository. It combines document loading, cleaning, chunking, embedding generation, persistent vector storage, semantic retrieval, context assembly, prompt construction, and answer generation with Ollama.

- [Phase 04 project README](phase-04-RAG-Basic/Readme.md)
- [Phase 04 indexing entry point](phase-04-RAG-Basic/main.py)
- [Complete RAG pipeline](phase-04-RAG-Basic/src/rag_pipeline.py)

### Pipeline components

| Component | Purpose |
|---|---|
| [Document loader](phase-04-RAG-Basic/src/document_loader.py) | Loads `.txt` documents and attaches source metadata |
| [Text processor](phase-04-RAG-Basic/src/text_processor.py) | Cleans whitespace and normalizes text |
| [Chunker](phase-04-RAG-Basic/src/chunker.py) | Splits documents into overlapping chunks |
| [Embedding engine](phase-04-RAG-Basic/src/embedding_engine.py) | Generates vectors with `all-MiniLM-L6-v2` |
| [Vector store](phase-04-RAG-Basic/src/vector_store.py) | Stores vectors and metadata in JSON and performs similarity search |
| [Retriever](phase-04-RAG-Basic/src/retriever.py) | Embeds a query and retrieves top-k chunks |
| [Context assembler](phase-04-RAG-Basic/src/context_assembler.py) | Deduplicates, orders, limits, and formats retrieved context |
| [LLM engine](phase-04-RAG-Basic/src/llm_engine.py) | Sends the final prompt to Ollama/Qwen |

### Pipeline flow

```text
Documents
   -> load
   -> clean
   -> chunk
   -> embed
   -> persist in the vector store

Question
   -> embed
   -> retrieve top-k chunks
   -> assemble context
   -> build grounded prompt
   -> Ollama / qwen3:4b
   -> answer
```

The indexing and query stages are intentionally separate. Run the indexing entry point when documents change, and use `RAGPipeline.ask()` for questions against the existing index.

### Tests and sample data

- [RAG pipeline test](phase-04-RAG-Basic/test/test_rag_pipeline.py)
- [Retrieval test](phase-04-RAG-Basic/test/test_retrieval.py)
- [Context assembly test](phase-04-RAG-Basic/test/test_context_assembler.py)
- [Embedding test](phase-04-RAG-Basic/test/test_embedding.py)
- [LLM test](phase-04-RAG-Basic/test/test_llm.py)
- [Sample documents](phase-04-RAG-Basic/documents/)
- [Persisted vector store](phase-04-RAG-Basic/data/vector_store.json)

## Running the Final Pipeline

Run commands from the `phase-04-RAG-Basic` directory because the code uses relative paths for `documents/` and `data/`.

### 1. Install the required Python packages

The final pipeline uses `sentence-transformers`, `numpy`, and `ollama`.

```powershell
pip install sentence-transformers numpy ollama
```

### 2. Start Ollama and ensure the model is available

```powershell
ollama pull qwen3:4b
```

Keep the Ollama service running before asking a question.

### 3. Build or update the vector store

```powershell
python main.py
```

This loads the documents in `documents/`, cleans and chunks them, generates embeddings, adds them to `data/vector_store.json`, and saves the index.

### 4. Ask a question

```powershell
python -c "from src.rag_pipeline import RAGPipeline; pipeline = RAGPipeline(); print(pipeline.ask('What is RAG?'))"
```

The pipeline loads the saved vector store, retrieves relevant chunks, limits and formats the context, sends a grounded prompt to Ollama, and prints the answer.

## Repository Map

```text
rag-from-basic/
├── README.md
├── phase-01-llm-fundamentals/
│   ├── theory/
│   └── mini-project/
├── phase-02-rag-components/
│   ├── theory/
│   ├── experiments/
│   ├── mini-vector-store/
│   └── mini-project/
├── phase-03-document-loading-and-processing/
│   ├── document_loader.py
│   ├── chunker.py
│   └── documents/
└── phase-04-RAG-Basic/
    ├── Readme.md
    ├── main.py
    ├── src/
    ├── test/
    └── documents/
```
