
from sentence_transformers import SentenceTransformer
from vector_store import MiniVectorStore

MODEL_NAME = "all-MiniLM-L6-v2"


def retrieve_documents(query, top_k=3):
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Loading vector store...")
    store = MiniVectorStore()
    store.load()

    print("Generating query embedding...")
    query_embedding = model.encode(query)

    print("Searching...")
    results = store.search(
        query_embedding,
        top_k=top_k
    )

    return results


if __name__ == "__main__":
    query = input("Ask a question: ")

    results = retrieve_documents(query, top_k=3)

    print("\n--- Retrieved Documents ---")

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")

        print("Content:", result["document"]["content"])

        print("Similarity:", result["similarity"])

        print("Metadata:", result["document"]["metadata"])
