from src.embedding_engine import EmbeddingEngine
from src.vector_store import VectorStore
from src.retriever import Retriever


def main():

    # embedding engine

    print("\nInitialize embedding engine....")

    embedding_engine = EmbeddingEngine()

    # initalize vectore store 

    print("\nLoading vector store...")

    vector_store = VectorStore(
        dimension=embedding_engine.dimension,
        model_name=embedding_engine.model_name
    )

    vector_store.load()

    if vector_store.count() == 0:
        print("Vector store is empty. run main.py first")
        return 

    print("Stored records:", vector_store.count())

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vectore_store=vector_store
    )

    # ----------------------------------
    # 4. Get user query
    # ----------------------------------

    query = input("\nAsk a question: ")

    # ----------------------------------
    # 5. Retrieve relevant chunks
    # ----------------------------------

    results = retriever.retrieve(
        query=query,
        top_k=3
    )

    # ----------------------------------
    # 6. Display retrieved results
    # ----------------------------------

    print("\n========== RETRIEVAL RESULTS ==========")

    if not results:
        print("No relevant chunks found.")
        return

    for index, result in enumerate(results, start=1):

        print("\n----------------------------------")

        print(f"Rank: {index}")
        print("Chunk ID:", result["id"])
        print("Source:", result["metadata"]["source"])

        print(
            "Similarity:",
            round(result["similarity"], 4)
        )

        print("\nRetrieved content:")
        print(result["content"])

    print("\n========== RETRIEVAL COMPLETE ==========")


if __name__ == "__main__":
    main()
