# Indexing and Retrieval

1. Indexing: How documents enter the RAG system and become searchable.
2. Retrieval: How the system finds relevant information when a user asks a question.


A RAG system has two major workflows:

A. Indexing pipeline — prepare knowledge

![alt text](image-10.png)

B. Retrieval pipeline — find knowledge

![alt text](image-11.png)


# Undersatnd the indexing pipeline

Ex::  employee leave-policy knowledge base.

"
Company Leave Policy

Employees receive 24 days of annual leave.

Employees can carry forward a maximum of 5 unused
annual leave days to the next year.

Employees receive 15 days of sick leave.
"

Step 1 — Document loading
The system reads documents from their original sources.

Examples:
Source	        Loader responsibility
PDF	            Extract text from PDF pages
TXT	            Read plain text
DOCX	        Extract paragraphs and tables
Website	        Extract relevant page content
Database	    Retrieve selected records

The output is typically text plus source information.

Step 2 — Cleaning and preprocessing

Raw extracted text may contain:
- Repeated headers and footers.
- Unnecessary whitespace.
- Broken line breaks.
- HTML tags.
- OCR errors.

We clean the content before chunking.

For example:

Before:
Employees receive     24 days
of annual leave.

After:
Employees receive 24 days of annual leave.


Cleaning should be conservative. Removing meaningful headings, table relationships, or section labels can damage the information.
Step 3 — Chunking and metadata

We divide the cleaned document into chunks.

For example:
Chunk 1

Employees receive 24 days of annual leave.
source: leave-policy.txt · chunk_id: 0

Chunk 2

Employees can carry forward a maximum of 5 unused annual leave days to the next year.
source: leave-policy.txt · chunk_id: 1

Chunk 3

Employees receive 15 days of sick leave.
source: leave-policy.txt · chunk_id: 2

Notice that each chunk has metadata.

Metadata is information about a chunk, rather than the main text itself.

Example:
{   "source": "leave-policy.txt",
    "chunk_id": 1,
    "department": "HR",    
    "document_type": "policy"
}

Why is this useful?

Imagine a company has 500 documents. Later, we might want to search only documents from the HR department.
Metadata lets us narrow the search without relying entirely on semantic similarity.

Step 4 — Generate embeddings

Now we convert each chunk into a vector using an embedding model.

"
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

chunks = [
    "Employees receive 24 days of annual leave.",
    "Employees can carry forward 5 unused annual leave days.",
    "Employees receive 15 days of sick leave."
]

embeddings = model.encode(chunks)

print(embeddings.shape)
"

Expected output:
(3, 384)

We now have three chunks, each represented by a 384-dimensional vector.

Step 5 — Store the records and build the searchable index
Each stored record conceptually contains:

{
    "id": "leave-policy-001",
    "text": "Employees receive 24 days of annual leave.",
    "embedding": [...],
    "metadata": {
        "source": "leave-policy.txt",
        "chunk_id": 0
    }
}

The vector store manages these records and makes them searchable.

Terminology distinction — two meanings of index
- Indexing pipeline: The entire process of preparing and ingesting documents.
- Vector index: A data structure that helps the vector database search vectors efficiently, such as an HNSW index.


# Understanding the retrieval pipeline

Now imagine a user asks:
How many annual leave days do employees receive?

The system needs to find the relevant chunks.

Step 1 — Receive the query
query = "How many annual leave days do employees receive?"

Step 2 — Generate a query embedding
We use the same compatible embedding model that we used during indexing.

query_embedding = model.encode(query)

The query becomes a 384-dimensional vector.

# Why use the same model?

Because the document vectors and query vector must belong to compatible embedding spaces. If you index with one unrelated model and query with another, similarity comparisons may become meaningless—even if their dimensions happen to match.

Step 3 — Search the vector store
We compare the query vector against stored document vectors.

Conceptually:
results = vector_store.search(query_embedding,top_k=3)

The vector store calculates similarity or distance and returns candidate records.

Step 4 — Apply metadata filters (optional)
Suppose the user asks about HR policy and we only want HR documents.

We could restrict retrieval to:
{    "department": "HR"}

This is called metadata filtering.
It is especially useful when a knowledge base contains multiple departments, customers, projects, document types, or versions.

Step 5 — Rank and return results
A retrieval result should contain more than just text.

For example:
"
{
    "id": "leave-policy-001",
    "text": "Employees receive 24 days of annual leave.",
    "metadata": {
        "source": "leave-policy.txt",
        "chunk_id": 0
    },
    "score": 0.87
}

"
The score helps us understand how closely the result matches the query.

One important detail: similarity scores and distance scores are not interchangeable. Higher cosine similarity generally means a closer match, while lower distance generally means a closer match. Always check what your vector database returns.

Step 6 — Pass results to the next stage
Retrieval doesn't generate the final answer.
It returns relevant documents. The next stage will assemble those documents into a context and send that context to the LLM.


# Important indexing concepts
The basic pipeline works, but real RAG systems need to manage documents over time. Let's understand the problems before improving our implementation.

A. Document IDs and deduplication
Every chunk should have a unique, stable ID.

A weak approach is assigning IDs based on the number of records already stored:

record_id = len(self.documents)

This works for a small demonstration, but it creates problems when documents are updated or re-indexed.

A better approach is to derive an ID from the source document and chunk position, or use a deterministic hash.

For example:
leave-policy.txt:chunk:0
leave-policy.txt:chunk:1
leave-policy.txt:chunk:2

Now the system can identify the same chunk across ingestion runs.

B. Insert vs upsert

These are two important database operations.
Operation	        Meaning
Insert / Add	    Add a new record
Upsert	            Insert if the ID doesn't exist; otherwise update it
Delete	            Remove a record
Get                 Retrieve records by ID or other conditions

Imagine you index a leave policy today, then run the indexing script again tomorrow.
Without deduplication, you might store the same chunks twice.
With stable IDs and upsert, you can update existing records instead of creating duplicates.

C. Incremental indexing
Suppose your knowledge base contains 1,000 documents.
One document changes.
Do you need to reprocess all 1,000 documents?
Usually, no.

An incremental indexing pipeline can:
1. Detect which source document changed.
2. Remove or replace its old chunks.
3. Process the updated document.
4. Generate new embeddings.
5. Store the updated chunks.

This saves processing time and embedding costs.

D. When should you re-index?

Some changes require more than updating one document.

Change	                                    What should happen?
One document's content changes	            Re-index that document
A new document is added	                    Index the new document
A document is deleted	                    Delete its stored chunks
Chunking strategy changes	                Reprocess affected documents
Embedding model changes	                    Regenerate embeddings for the corpus
Embedding model configuration changes	    Usually re-index to maintain consistency

Important: If you change the embedding model, don't mix old document embeddings with new query embeddings. Re-embed the corpus using the new compatible model.

