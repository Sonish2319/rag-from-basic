from src.embedding_engine import EmbeddingEngine
from src.chroma_store import ChromaStore
from src.retriever import Retriever


def main():

    print("\n========== SEMANTIC SEARCH TEST ==========")

    # 1. Initialize embedding engine
    embedding_engine = EmbeddingEngine()

    # 2. Initialize ChromaDB
    store = ChromaStore()

    collection = store.get_collection(
        name="knowledge_base"
    )

    # 3. Initialize retriever
    retriever = Retriever(
        collection=collection,
        embedding_engine=embedding_engine
    )

    # 4. Ask a question
    query = "What is AI?"

    print("\nUser query:", query)

    # 5. Retrieve Top-K results
    results = retriever.search(
        query=query,
        top_k=3
    )

    

    if results is None:
        return

    # 6. Display results
    print("\n========== RETRIEVED RESULTS ==========")

    for index, record_id in enumerate(results["ids"][0]):

        document = results["documents"][0][index]

        metadata = results["metadatas"][0][index]

        distance = results["distances"][0][index]

        print(f"\nResult {index + 1}")

        print("ID:", record_id)

        print("Document:", document)

        print("Metadata:", metadata)

        print("Cosine distance:", round(distance, 4))

        print("Cosine similarity:", round(1 - distance, 4))

    print("\n========== SEARCH COMPLETE ==========")


if __name__ == "__main__":
    main()