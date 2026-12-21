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



# Similarity Search and Top-K Retrieval

What is similarity search?

Similarity search is the process of finding vectors that are closest to a given query vector.

Remember our embedding model:
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")

It converts text into numerical vectors.

For example:
Text	                                                Vector (simplified)
Employees receive 24 days of annual leave.	            [0.21, 0.75, 0.32]
Employees receive 15 days of sick leave.	            [0.19, 0.69, 0.41]
The company uses PostgreSQL.	                        [0.82, 0.12, 0.05]

Now conideer this query :

How many annual leave days do employees get?

The embedding model converts it into another vector.
The search system compares that query vector with the stored vectors and finds the closest matches.

![alt text](image-12.png)

Note:: The important point is that similarity search focuses on semantic relationships, not just exact word matches.

# How do we calculate similarity?
There are several mathematical approaches.

The most important ones for RAG are:
1. Cosine similarity
2. Euclidean distance (L2 distance)
3. Dot product / inner product


A. Cosine similarity
Cosine similarity measures the angle between two vectors.

It focuses on the direction of the vectors rather than their absolute magnitude.

Formula:

![alt text](image-13.png)


Typical interpretation:
Score	    General interpretation
1.0	        Same direction
0.8	        Strong directional similarity
0.5	        Some directional similarity
0.0	        Perpendicular directions
-1.0	    Opposite directions

# What is Top-K retrieval?

Top-K means retrieving the K highest-ranked results from a search.

For example, suppose our database contains these five chunks:

Chunk	    Content	Similarity                                              score
C1	        Employees receive 24 days of annual leave.	                    0.91
C2	        Employees can carry forward 5 unused leave days.	            0.84
C3	        Employees receive 15 days of sick leave.	                    0.72
C4	        Employees can recover passwords through account settings.	    0.31
C5	        The company uses PostgreSQL.	                                0.12

If we choose:
top_k = 3

The retrieval system returns:
1. C1
2. C2
3. C3

The system doesn't necessarily retrieve every document. It retrieves only the selected results.

# Top-K is not the same as relevance

This is one of the most important concepts in retrieval engineering.

Suppose we search for:
How many annual leave days do employees receive?

Our database returns:
Rank	Chunk	                                            Score
1	    Employees receive 24 days of annual leave.	        0.88
2	    Employees receive 15 days of sick leave.	        0.83
3	    Employees can carry forward 5 unused leave days.	0.79

All three might be reasonably related to leave policies.
But the second chunk doesn't directly answer the question.
The vector search system has ranked chunks by similarity, not verified whether each chunk provides the exact answer.

This distinction matters:
- Similarity: How close are the vectors?
- Relevance: Does the retrieved content actually help answer the user's question?
- Answerability: Does the retrieved content contain sufficient evidence to answer it?

A high similarity score does not guarantee that a chunk is useful.

# Context Assembly and Generation

How do we give the retrieved information to an LLM so that it can generate an accurate answer?
That's the responsibility of context assembly and generation.

What is context assembly?

Imagine that the retrieval system returns these three chunks:

Chunk 1
Employees receive 24 days of annual leave.

Chunk 2
Employees can carry forward a maximum of 5 unused annual leave days to the next year.

Chunk 3
Employees receive 15 days of sick leave.

Now the user asks:
How many annual leave days do employees receive?

We could send all three chunks directly to the LLM.

But context assembly asks:
- Which chunks are useful?
- Are there duplicate chunks?
- Should chunks be reordered?
- Should we include source information?
- How much context should we send?
- Is there enough information to answer?

-> Context assembly is the process of preparing retrieved documents into a structured context that an LLM can understand.

A. Selecting relevant chunks
Suppose retrieval returns five chunks, but only two directly support the answer.

We should avoid sending unnecessary information if we can confidently identify the relevant evidence.
However, don't discard a chunk simply because it doesn't contain the exact words in the question. It might contain supporting information or a necessary condition.

B. Removing duplicate information

Suppose two retrieved chunks contain:
Employees receive 24 days of annual leave.
and:
The annual leave entitlement for employees is 24 days.

They communicate nearly identical information.

Sending both may waste context space.

A production system may use exact deduplication, similarity-based deduplication, or a reranker to reduce redundancy.

C. Ordering chunks
The order of information in the prompt can matter.
For example:
Context:

[1] Employees receive 24 days of annual leave.
[2] Employees can carry forward a maximum of
5 unused annual leave days.
[3] Employees receive 15 days of sick leave.

A useful starting approach is to place the most relevant evidence first.

However, the optimal ordering can depend on the LLM and task. Some models are sensitive to where information appears in a long context.

D. Preserving source information
We should preserve metadata while assembling context.

For example:
Source: leave-policy.txt
Page: 2
Chunk: 0

Employees receive 24 days of annual leave.

Why?
Because later we may want to tell the user where an answer came from.
This is the foundation of source citations in RAG applications.

# What is prompt construction?
Now that we have assembled the context, we need to instruct the LLM how to use it.
This is called prompt construction.

A RAG prompt generally contains three main parts:
1. Instructions — tell the LLM what to do.
2. Retrieved context — provide the external knowledge.
3. User question — tell the LLM what to answer.

For example: RAG prompt structure

SYSTEM INSTRUCTIONS
You are an assistant that answers questions using the supplied context. Do not invent information. If the answer is not available in the context, say so.

RETRIEVED CONTEXT
Employees receive 24 days of annual leave.
Employees can carry forward a maximum of 5 unused annual leave days to the next year.

USER QUESTION
How many annual leave days do employees receive?

Expected behavior
Answer using the supplied evidence and avoid unsupported claims.


Why are instructions important?
Without clear instructions, the LLM might:
- Use its pretrained knowledge instead of the supplied documents.
- Make assumptions when context is incomplete.
- Add information that wasn't present in the retrieved chunks.
- Present uncertain information as fact.
Instructions help guide the model, but they cannot guarantee perfect grounding. The model can still make mistakes.
A critical distinction: context is not a knowledge update
When we send retrieved chunks to an LLM, we are not permanently teaching it those documents.

We are supplying information for that particular inference request.

The model's learned parameters remain unchanged.

This is why RAG can use updated documents without fine-tuning the LLM every time.


# Context window and token management

Now that we're assembling context, token limits become important.
Imagine:
- User question: 30 tokens.
- System instructions: 100 tokens.
- Retrieved chunks: 8,000 tokens.
- Expected answer: 500 tokens.

Total approximate token requirement:30+100+8000+500=8630

The prompt and expected generation must fit within the model's available context capacity.

If the context is too large, the request might exceed the model's limit or become inefficient.
How can we control context size?
Some approaches:
1. Reduce the number of retrieved chunks.
2. Improve chunking so that each chunk contains focused information.
3. Remove duplicate chunks.
4. Filter irrelevant results.
5. Use contextual compression to retain only useful portions.
6. Rerank results before selecting the final context.
We'll study advanced retrieval and compression techniques in Phase 7.

Important: Don't simply truncate context blindly. You might remove the exact sentence needed to answer the question.

