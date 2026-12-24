
import chromadb


def main():

    # Initialize persistent database
    client = chromadb.PersistentClient(
        path="data/chroma_db"
    )

    # Create or retrieve a test collection
    collection = client.get_or_create_collection(
        name="setup_test"
    )

    # Insert a test record
    # upsert() inserts or updates the record with that ID rather than creating a duplicate.
    
    collection.upsert(
        ids=["test_001"],
        documents=[
            "ChromaDB is a vector database used in AI applications."
        ],
        embeddings=[
            [0.1, 0.2, 0.3]
        ],
        metadatas=[
            {"source": "setup_test"}
        ]
    )

    print("Test record inserted.")

    # Display collection count
    print("Record count:", collection.count())

    # Retrieve the record by ID
    result = collection.get(
        ids=["test_001"]
    )

    print("\nRetrieved record:")
    print("ID:", result["ids"][0])
    print("Document:", result["documents"][0])
    print("Metadata:", result["metadatas"][0])


if __name__ == "__main__":
    main()
