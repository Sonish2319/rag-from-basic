Basic RAG Engine

![alt text](image.png)


    Simple Pipeline:

        Document ingestion
        Load and process documents
                |
        Chunking
        Split documents into manageable chunks
                |
        Embedding generation
        Sentence Transformers
                |
        Vector storage
        NumPy + JSON, implemented by us
                |
        User query
                |
        Semantic retrieval
        Similarity search + Top-K
                |
        Context assembly
                |
        Ollama + Qwen
        Answer generation
                |
        Final RAG response


# Document loading workflow

documents/
python.txt · machine_learning.txt · rag.txt
|
Document Loader
Find files → Read content → Extract metadata
|
Structured documents

[
    {
        "content": "Python is...",
        "metadata": {
            "source": "python.txt"
        }
    }
]


#  Why use a structured document?
We could simply load the text as a string, but that would lose useful information about its origin.

Instead, each document will have two main fields:
Field	Purpose
content	Actual text extracted from the file
metadata	Information about the source, such as filename and file path

# Text Cleaning and Preprocessing

The objective is to transform raw document text into cleaner, more consistent text before splitting it into chunks.
This matters because poor-quality input can affect chunking, embeddings, and ultimately retrieval quality.

Understand the cleaning operations

1. Remove leading and trailing whitespace

-> Python's .strip() removes whitespace at the beginning and end of a string.

ex:

text = "   Python is powerful.   "
cleaned = text.strip()
print(cleaned) => Python is powerful.


2. Normalize multiple spaces

-> Use regular expressions to replace repeated spaces and tabs with a single space.

Ex::

import re
text = "Python    is    powerful."
cleaned = re.sub(r"[ \t]+", " ", text)
print(cleaned) => Python is powerful.

3. Normalize excessive blank lines

Sometimes documents contain too many empty lines.

Ex::

text = """Python is powerful.



It is easy to learn.
"""
cleaned = re.sub(r"\n{3,}", "\n\n", text)
print(cleaned)


# Chunking

Why do we need chunking?
Imagine we have a document containing 10,000 words about Python.

A user asks:
What is Python commonly used for?

We don't necessarily want to retrieve the entire 10,000-word document.

Instead, we want to retrieve a smaller section containing relevant information.

Ex::

![alt text](image-1.png)

Instead of embedding one huge document, we embed multiple smaller chunks.

This allows the retriever to find more specific information.

The chunking formula
For fixed-size character chunking:

Step = Chunk Size - Overlap

Ex::

- Chunk size = 1000 characters
- Overlap = 200 characters
- Step = 800 characters
The next chunk begins 800 characters after the previous chunk's starting position.



# Embedding Generation

Now comes one of the most important stages of RAG: converting text into numerical vectors called embeddings.

An embedding model converts pieces of text into numerical representations that capture semantic information.

![alt text](image-2.png)

# What is an embedding model?
An embedding model is a neural network trained to transform text into numerical vectors.

For our project, we'll use all-MiniLM-L6-v2.

all-MiniLM-L6-v2

A lightweight sentence embedding model.
- Produces 384-dimensional embeddings.
- Suitable for semantic similarity tasks.
- Can run locally on your computer.

# Embedding Process

                Input text
                |
                v
                Tokenizer
                |
                v
                Token IDs
                |
                v
                Transformer model
                |
                v
                Token representations
                |
                v
                Pooling
                |
                v
                Sentence embedding
                |
                v
                384-dimensional vector

# Vector Storage

we'll build our own basic vector store using:
- Python
- NumPy
- JSON
- Sentence Transformers (our existing embedding engine)

Our implementation will have two main operations.

When indexing documents:

Document chunks
      |
      v
Embedding Engine
      |
      v
Generated vectors
      |
      v
Vector Store
      |
      v
Save to JSON


B. Load records

When restarting the application:

JSON storage
      |
      v
Load records
      |
      v
Vector Store in memory
      |
      v
Ready for retrieval

This is called persistence.

Persistence means that data survives application restarts.

We'll use a JSON file:

A simplified record will look like this:

{
    "id": "python.txt_chunk_0",
    "content": "Python is a programming language.",
    "metadata": {
        "source": "python.txt",
        "chunk_index": 0
    },
    "embedding": [
        0.021,
        -0.043,
        0.018
    ]
}


# Similarity Search Engine

How do we find the most relevant document chunks when a user asks a question?

1. Understand the problem

Imagine our vector store contains these chunks:

ID	Content
C1	Python is a programming language.
C2	Machine learning allows computers to learn from data.
C3	RAG combines retrieval with language generation.
C4	Python is widely used in artificial intelligence.

A user asks:
Which programming language is commonly used for AI?

Our system must identify that C1 and C4 are more relevant than C2 and C3.

However, we don't want to search only for exact keyword matches.

We want to compare the semantic meaning of the question with the semantic meaning of each stored chunk.

This is where vector similarity comes in.


# Understand the similarity search workflow

![alt text](image-3.png)

There are five major operations:
1. Convert the user question into an embedding.
2. Load stored embeddings.
3. Calculate similarity.
4. Rank chunks.
5. Return the Top-K results.

