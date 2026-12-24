# ChromaDB

# What is ChromaDB?
-> An open-source vector database designed for AI applications. It stores embeddings alongside documents and metadata and provides similarity search and filtering.

# Why do we need a vector database?

Imagine we have 100,000 document chunks.

Each chunk has:
- An ID.
- Text content.
- An embedding (384-dimensional in our project).
- Metadata describing its source.

We need to find the most relevant chunks for a user's question.

A normal relational database such as MySQL is excellent for structured data and exact filtering. 
However, semantic similarity search requires additional vector-search functionality.

A vector database is designed to store and retrieve vector representations efficiently.

For example:

User query:

"What is machine learning?"

ChromaDB can search for semantically related content such as:
- Computers learning patterns from data.
- Training models using datasets.
- Predictive algorithms.
- Supervised and unsupervised learning.

The wording doesn't need to match exactly.

# ChromaDB architecture

![alt text](image.png)

Components:

A. Client

The client is the interface your Python application uses to communicate with ChromaDB.

Ex::

import chromadb

client = chromadb.PersistentClient(
    path="./chroma_data"
)

B. Database

A database provides an organizational boundary for collections.

C. Collection

A collection is a logical group of documents, embeddings, and metadata.
Think of it somewhat like a table in MySQL.

Ex::

ChromaDB
│
└── Database
    │
    ├── python_documents
    │
    ├── machine_learning_documents
    │
    └── rag_documents

D. Records
A record is an individual entry stored inside a collection.

Ex::

{
    "id": "python_chunk_001",

    "document": "Python is widely used in artificial intelligence.",

    "embedding": [0.12, -0.34, 0.56, ...],

    "metadata": {
        "source": "python.txt",
        "category": "programming",
        "chunk_index": 0
    }
}


Note:: the embedding is a numerical vector, while the document is the original text. They are related, but they are not the same thing.


Q. Does ChromaDB generate embeddings?
This is an important concept.
ChromaDB can handle embedding generation, but it doesn't require you to use its embedding functions.

There are two approaches.

![alt text](image-1.png)


# How does ChromaDB perform similarity search?

Suppose we have stored these embeddings:

ID	Document
001	Python is used in AI development.
002	Machine learning learns patterns from data.
003	Football is a popular sport.

A user asks:
"What programming language is used for artificial intelligence?"

Our embedding model converts this query into a vector.

ChromaDB compares that vector against stored vectors and retrieves the nearest matches.

The underlying vector index helps avoid implementing a full brute-force search ourselves.

One important distinction:
- Similarity: Higher is better when using cosine similarity scores.
- Distance: Lower is better when using cosine distance.


# How will we use ChromaDB?
ChromaDB supports two main local-development approaches:

Client	                        Purpose

chromadb.Client()	            In-memory database; useful for temporary experiments
chromadb.PersistentClient()	    Local database that persists data between application runs


Verify persistence
Let's understand the difference between in-memory and persistent storage practically.

![alt text](image-2.png)


Understand the client types

Client	                            Storage	                    Typical use
chromadb.Client()	                In-memory                   Experiments
chromadb.PersistentClient()	        Local disk	                Local development
chromadb.HttpClient()	            Remote Chroma server	    Client-server deployment


# Collection 

A collection is a logical container inside ChromaDB that stores related records.
Think of it like a table in a relational database, although its internal behavior is different.

For example, our Document Knowledge Base might eventually contain:

![alt text](image-3.png)

Each collection can contain many records. A record generally includes:
- id — unique identifier.
- document — original text.
- embedding — numerical vector representing the text.
- metadata — additional information about the record.


# Creating a Collection

ChromaDB provides two commonly used methods

Method A: create_collection()
Creates a new collection. It raises an error if a collection with that name already exists.

collection = client.create_collection(
    name="python_documents"
)

Method B: get_or_create_collection()
Creates the collection if it doesn't exist; otherwise, returns the existing collection.

collection = client.get_or_create_collection(
    name="python_documents"
)


# Collection Configuration
When creating a collection, we can configure how ChromaDB measures similarity between vectors.

The most important setting for us is:

hnsw:space
It determines the distance metric used by the HNSW vector index.

ChromaDB supports three common choices:

Metric	            Meaning	                            General behavior
cosine	            Cosine distance	                    Measures vector direction
l2	                Squared Euclidean distance	        Measures geometric distance
ip	                Inner product distance	            Based on vector dot product

A key distinction: these are distance metrics, so smaller distance means more similar.

# Documents, IDs, Embeddings and Metadata

# Q What exactly does ChromaDB store inside a collection?

1. Anatomy of a ChromaDB record
A ChromaDB record can contain four important fields:

![alt text](image-4.png)

2. IDs — Identifying records
Every record in a ChromaDB collection needs a unique ID.

Ex::

ids = [
    "python_chunk_001",
    "python_chunk_002",
    "python_chunk_003"
]

Why do we need IDs?

Imagine we have 10,000 document chunks stored in ChromaDB.

We need a reliable way to:
- Retrieve a specific chunk.
- Update an existing chunk.
- Delete a particular chunk.
- Avoid accidentally inserting duplicate records.
IDs provide that identity.

Important: IDs must be unique within a collection, not necessarily across the entire database.

3. Documents — Original text
The document field contains the actual text we want to retrieve.

Ex::

documents = [
    "Python is a high-level programming language.",
    "Machine learning enables computers to learn from data.",
    "RAG combines information retrieval with text generation."
]

Why store the original document?
Because embeddings alone cannot provide the original readable text.

Consider this:
Embedding:
[0.12, -0.45, 0.78, 0.11, ...]


This vector represents semantic information, but it isn't the original sentence.

During retrieval, we usually want ChromaDB to return the original text so that we can provide it to our LLM as context.

Important: A document is optional when adding a record if you provide an embedding directly. However, our RAG knowledge base will store both the original document and its embedding.

4. Embeddings — Numerical representation
This is the most important field for semantic retrieval.
An embedding model transforms text into a numerical vector.

For example:
Input:
"Python is a programming language."

Embedding:
[0.12, -0.45, 0.78, 0.11, ...]

Our selected model: all-MiniLM-L6-v2

Produces:
384 dimensions
That means every text input produces a vector containing 384 numerical values.

Why store embeddings?
Because semantic search compares numerical vectors rather than searching only for matching words.

For example:
- Query: "How can I build a website?"
- Document: "JavaScript is commonly used for web development."
These sentences don't share many exact words, but their meanings are related.

An embedding model can represent this semantic relationship, allowing vector search to find relevant content.
Who generates the embedding?
There are two approaches:

Approach A — ChromaDB generates embeddings

You configure an embedding function on the collection and provide documents.

Approach B — You generate embeddings externally

You generate vectors using Sentence Transformers and pass them to ChromaDB.

5. Metadata — Additional information
Metadata describes the document without being the document itself.

Ex::

metadatas = [
    {
        "source": "python.txt",
        "category": "programming",
        "page": 1
    }
]

# How ChromaDB returns records
ChromaDB provides two useful methods:
- collection.get() retrieves records by ID or filters.
- collection.query() finds records based on vector similarity.

# Adding and Storing Documents

The ingestion process looks like this:

![alt text](image-5.png)

This is called the document ingestion pipeline.

One important distinction: ChromaDB stores the resulting chunks and their embeddings. It does not automatically perform our entire document-loading and chunking pipeline.

# ChromaDB methods for inserting records

ChromaDB provides two important methods.

A. add()
Adds new records to a collection.

Ex::

collection.add(
    ids=["python_001"],
    documents=["Python is a programming language."]
)

If an ID already exists, add() will not overwrite that existing record. It reports an error for duplicate IDs.

B. upsert()
Inserts a record if it doesn't exist, or updates it if its ID already exists.

ex::

collection.upsert(
    ids=["python_001"],
    documents=["Python is a high-level programming language."]
)

Important: upsert() updates the fields supplied for the matching ID. If we want to replace the complete record consistently, we'll provide all its fields.


# Querying and Similarity Search

How do we retrieve relevant information from our stored documents when a user asks a question?

What is similarity search?
Similarity search finds records whose embeddings are closest to a query embedding.

Imagine our knowledge base contains these documents:

ID	                            Document
python_chunk_000	            Python is a high-level programming language.
python_chunk_001	            Python supports object-oriented programming.
machine_learning_chunk_000	    Machine learning is a branch of AI.
rag_chunk_000	                RAG combines retrieval with generation.

Now a user asks:
How can computers learn from data?

Our system doesn't simply look for the exact words in the documents.

Instead, it:
1. Converts the user's question into an embedding.
2. Compares that embedding with stored document embeddings.
3. Finds the most similar vectors.
4. Returns the corresponding document chunks.

This is called semantic search.

2. The complete retrieval flow

![alt text](image-6.png)

Notice that the query goes through the same embedding model used for the stored documents.
This is essential. Both must be represented in the same embedding space.

3. ChromaDB query() method
ChromaDB provides the collection.query() method for similarity search.

Ex::
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

Let's understand the parameters.

Parameter	                Purpose
query_embeddings	        Vector representation of the query
n_results	                Number of nearest records to return
where	                    Filter by metadata
where_document	            Filter by document content
include	                    Select returned fields

What is Top-K?
Top-K means retrieving the K most relevant results.

For example:
n_results=3

means ChromaDB returns the three nearest matching records.


Important distinction — get() vs query()

Feature	                    get()	                        query()
Purpose	                    Retrieve existing records	    Similarity search
Search by ID	            Yes	                            No
Vector similarity	        No	                            Yes
Metadata filtering	        Yes	                            Yes
Document content filtering	Yes, using where_document	    Yes, using where_document
Returns distances	        No                          	Yes
