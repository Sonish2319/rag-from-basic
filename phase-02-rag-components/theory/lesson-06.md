# RAG-Componenet: Vector Database

-> A vector database is a system designed to store, manage, and search <b>numerical vectors</b>.
-> In RAG, those vectors are usually embeddings generated from document chunks.

For example, suppose we have three chunks:
Chunk	                    Text
1	                        Employees receive 24 days of annual leave.
2	                        Employees receive 15 days of sick leave.
3	                        Employees can carry forward 5 days of leave.

embedding model converts each chunks into a vector.

ex::

chunk_1 = [0.21, 0.45, 0.87, 0.12]
chunk_2 = [0.32, 0.18, 0.64, 0.91]
chunk_3 = [0.28, 0.49, 0.81, 0.16]

These are simplified four-dimensional examples. A real embedding might contain 384, 768, 1024, or more dimensions.
A vector database stores the vectors alongside their associated information.

Conceptual vector database record:

Record 001                          Vector
ID
chunk_001
Document text
Employees receive 24 days of annual leave.
Embedding
[0.21, 0.45, 0.87, 0.12, ...]
Metadata
source: leave-policy.pdf, page: 1

A vector database therefore does more than store a list of floating-point numbers.

It manages the relationship between:
- A unique record ID.
- The embedding vector.
- The original text or document content.
- Metadata describing the source.


# Q. Why not use a traditional database?
You might be thinking:
"We already have MySQL. Why can't we just store embeddings in MySQL?"

Good question.
You can store vectors in traditional databases, especially when they support vector data types and vector indexes.
But traditional relational databases are primarily designed around structured data and operations such as:
SELECT *
FROM employees
WHERE department = 'HR';

This finds records based on explicit values.

Semantic search asks a different question:
Find the document chunks whose meanings are most similar to this question.

For example:
Query:
"How do I recover my account?"

Stored documents:
1. Reset your password from account settings.
2. Recover forgotten login credentials.
3. How to configure database backups.

The first two may be semantically relevant even though they don't contain the exact same words as the query.
This requires vector similarity search.

Traditional search vs semantic search:

Traditional keyword search
Query: "recover account"
Looks for matching words or terms, depending on the search engine.
Possible result
"How to recover an account"

Semantic vector search
Query: "recover account"
Converts the query into a vector and compares it with document vectors.

Possible results
- How to recover an account.
- Reset your forgotten password.
- Restore access to your login.


Neither approach is universally superior.

Keyword search is useful for exact identifiers, names, codes, and phrases. Semantic search is useful when meaning matters more than exact wording.


What exactly do we store?
Let's understand the typical information stored for each chunk.

Consider this document:
"Employees receive 24 days of annual leave."

After embedding generation, we might store:

Stored          vector record
ID              chunk_001
Document	    Employees receive 24 days of annual leave.
Embedding	    [0.21, 0.45, 0.87, ...]
Source	        leave-policy.pdf
Page	        3
Chunk ID	    1


Why store the original text?
Because after retrieving a matching vector, we need the corresponding text to give the LLM useful context.

Why store metadata?

Because we may want to:
- Identify the original source.
- Return page references.
- Filter by department.
- Filter by document type.
- Track document versions.
- Delete or update records belonging to a particular document.
Why store IDs?

Because every record needs an identifier so that we can retrieve, update, or delete it.

# What is a collection?
A collection is a logical group of vector records.
Think of it as a container for related embeddings.

For example:
Vector database

hr_documents
Employee handbook, leave policy, salary policy
chunk_001 · chunk_002 · chunk_003

technical_documents
API documentation, architecture, code guides
chunk_101 · chunk_102 · chunk_103

product_documents
Product manuals, specifications, FAQs
chunk_201 · chunk_202 · chunk_203

Collections help organize data by application, tenant, subject, or use case.

For example, in ChromaDB:
collection = client.create_collection(name="hr_documents")

# Q. How does a vector database search?

Suppose we have stored 100,000 document embeddings.

A user submits:
How many annual leave days do employees get?

The system generates an embedding for the question:
query_embedding = [0.23, 0.41, 0.82, ...]

The database compares this query vector with stored document vectors.

It then returns the most similar records.

This is called <b> nearest-neighbor search</b>.

6.1 Exact nearest-neighbor search
The simplest approach is to compare the query vector against every stored vector.

For example:
Query vector
    |
    +---- Compare with Vector 1
    |
    +---- Compare with Vector 2
    |
    +---- Compare with Vector 3
    |
    +---- Compare with Vector 4
    |
    +---- Compare with Vector 5
    |
    v
Calculate similarity scores
    |
    v
Sort results
    |
    v
Return top K


Let's say we get:
Document	Cosine similarity
Chunk 1	    0.94
Chunk 2	    0.87
Chunk 3	    0.72
Chunk 4	    0.31
Chunk 5	    0.18

The database returns the highest-scoring results.
This is called Exact Nearest Neighbor (ENN) search or brute-force search.

Advantages:
- Compares against every vector.
- Finds the exact nearest neighbors under the chosen metric.
- Useful for small datasets and evaluation.
Disadvantages:
- Becomes expensive with large collections.
- Requires many vector comparisons.
- Can increase query latency as the collection grows.


# Approximate Nearest Neighbor (ANN) search

Now imagine comparing a query against 10 million vectors.
Comparing every vector might be too expensive for a low-latency application.

Instead, many vector databases use <b>approximate nearest-neighbor algorithms</b>.

ANN algorithms search efficiently for vectors that are likely to be among the nearest neighbors without necessarily checking every vector.
newsletter.theaiedge.io

![alt text](image-9.png)

A common indexing algorithm is HNSW (Hierarchical Navigable Small World).

HNSW builds a graph of connected vectors.

Instead of comparing a query with every vector, the search navigates through this graph toward promising candidates.

Conceptually:
               Query
                 |
                 v
           Starting node
                 |
          Navigate graph
                 |
         Find closer nodes
                 |
         Refine candidates
                 |
                 v
          Return top K


Exact vs approximate search::

Feature	                Exact search	                ANN search
Checks every vector	    Yes	                            Not necessarily
Accuracy	            Exact nearest neighbors	        Approximate
Speed on large datasets	Can be slower	                Often faster
Index required	        Not necessarily	                Usually
Trade-off	            Computation	                    Speed vs recall

ANN introduces a trade-off.
You may get a much faster search, but occasionally miss a true nearest neighbor.
This is why vector search systems have parameters that control search quality and performance.
Important: ANN does not mean random search. It uses structured indexing algorithms to find good candidates efficiently.

# What is a vector index?

A vector index is a data structure that helps the database search vectors efficiently.
Think of a traditional database index.Without an index, a database may need to scan many records to find a matching value.With an appropriate index, it can locate candidates more efficiently.Vector indexes serve a similar purpose, but they are designed for nearest-neighbor search.

Note:: The embedding model and vector database have separate responsibilities:

Component	        Responsibility
Embedding model	    Converts text into vectors
Vector database	    Stores and searches vectors
Retriever	        Requests relevant records from the database
LLM	                Generates an answer using retrieved context


Some Vector DBs:

ChromaDB
FAISS
Pinecone
Qdrant


# Important vector database concepts

Term	                    Meaning
Vector	                    Numerical representation of text
Collection	                Logical group of vector records
Record / Point	            One stored vector and its associated data
ID	                        Unique identifier for a record
Metadata	                Information about the source or record
Index	                    Data structure that accelerates search
Distance metric	            Method used to compare vectors
Persistence	                Keeping data across application restarts
Filtering	                Restricting search to records matching conditions
Upsert	                    Insert a record or update it if it already exist

# Vector dimensions must match

Suppose we use an embedding model that produces 384-dimensional vectors.

Our collection contains:
document_embedding = [0.1, 0.2, ...]  # 384 values

The query embedding must also have 384 dimensions.

You cannot meaningfully compare:
Document embedding: 384 dimensions
Query embedding:    768 dimensions

The dimensions are incompatible.
Even when two embedding models produce the same number of dimensions, their vector spaces may not be compatible.
For this reason, keep the same embedding model and compatible configuration for indexing and querying.

# Distance metric matters
Different vector databases support different distance metrics and configurations.

Common choices:
- Cosine distance.
- Euclidean distance.
- Inner product / dot product.
For example, ChromaDB supports squared L2, cosine, and inner-product distance spaces.

The choice should match the embedding model and retrieval design.

# Metadata filtering
Imagine your database contains 100,000 records.

A user asks:
What is our annual leave policy?

But the application should search only HR documents.

You can use metadata filtering:
{    "department": "HR"}

Conceptually, the database searches only the matching records.
This can make retrieval more relevant and help enforce application-level search boundaries when filters are correctly designed.

# Updating and deleting
Suppose the company updates its leave policy.

The old document says:
Employees receive 20 days of annual leave.

The new document says:
Employees receive 24 days of annual leave.

Your application must handle the change.

Typical operations include:
INSERT  -> Add new vector records
UPSERT  -> Insert or update records
QUERY   -> Search for similar records
GET     -> Retrieve records by ID or filter
DELETE  -> Remove records

A production ingestion pipeline should also track document versions and remove obsolete chunks. Otherwise, the vector database might return outdated information.

