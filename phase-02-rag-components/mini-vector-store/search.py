
from pathlib import Path

from sentence_transformers import SentenceTransformer
from vector_store import MiniVectorStore


# Find project directory
BASE_DIR = Path(__file__).resolve().parent


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Initialize vector store
store = MiniVectorStore(BASE_DIR / "data")


# Load existing vectors and documents
store.load()

print("Vector store loaded successfully!")
print("Total documents:", len(store.documents))


# User query
query = "How many annual leave days do employees get?"


# Convert query into an embedding
query_embedding = model.encode(
    query,
    convert_to_numpy=True
)


# Search stored vectors
results = store.search(
    query_embedding,
    top_k=3
)


# Display results
print("\nSearch Query:", query)
print("\nSearch Results:")

for rank, result in enumerate(results, start=1):

    document = result["document"]
    similarity = result["similarity"]

    print(f"\nRank: {rank}")
    print(f"Document ID: {document['id']}")
    print(f"Content: {document['page_content']}")
    print(f"Metadata: {document['metadata']}")
    print(f"Similarity: {similarity:.4f}")
