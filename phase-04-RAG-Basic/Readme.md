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

