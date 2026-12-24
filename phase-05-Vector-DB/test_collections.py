from src.chroma_store import ChromaStore


def main():

    print("\n========== COLLECTION TEST ==========")

    # Initialize ChromaDB
    store = ChromaStore()

    # 1. Create a collection
    collection = store.create_collection(
        name="python_documents",
        distance_metric="cosine"
    )

    store.create_collection(
    name="machine_learning_documents",
    distance_metric="cosine"
)

    store.create_collection(
        name="rag_documents",
        distance_metric="cosine"
    )

    print("\nCollection created/retrieved!")

    # 2. Display collection name
    print("Name:", collection.name)

    # 3. Display collection metadata
    print("Metadata:", collection.metadata)

    # 4. Display record count
    print("Record count:", collection.count())

    # 5. List all collections
    print("\nAvailable collections:")

    for item in store.list_collections():

        # Supports Chroma versions that return either
        # collection objects or collection names.
        collection_name = (
            item.name if hasattr(item, "name") else item
        )

        print("-", collection_name)

    print("\n========== TEST COMPLETE ==========")


if __name__ == "__main__":
    main()