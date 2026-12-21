
from src.embedding_engine import EmbeddingEngine
from src.vector_store import VectorStore


def main():

    # ---------------------------------
    # 1. Load embedding engine
    # ---------------------------------

    embedding_engine = EmbeddingEngine()

    # ---------------------------------
    # 2. Load existing vector store
    # ---------------------------------

    vector_store = VectorStore(
        dimension=embedding_engine.dimension,
        model_name=embedding_engine.model_name
    )

    vector_store.load()

    print("\nStored records:", vector_store.count())

    # ---------------------------------
    # 3. Get user query
    # ---------------------------------

    query = input("\nAsk a question: ")

    # ---------------------------------
    # 4. Generate query embedding
    # ---------------------------------

    query_embedding = embedding_engine.generate_embedding(
        query
    )

    # ---------------------------------
    # 5. Search vector store
    # ---------------------------------

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=3
    )

    # ---------------------------------
    # 6. Display results
    # ---------------------------------

    print("\nSEARCH RESULTS")

    if not results:
        print("No records found.")
        return

    for index, result in enumerate(results, start=1):

        print("\n------------------------------")

        print(f"Rank: {index}")

        print("Chunk ID:", result["id"])

        print("Source:", result["metadata"]["source"])

        print(
            "Similarity:",
            round(result["similarity"], 4)
        )

        print("Content:")

        print(result["content"])


if __name__ == "__main__":
    main()
