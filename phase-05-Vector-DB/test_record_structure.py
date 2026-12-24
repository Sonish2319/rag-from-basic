import chromadb

from src.embedding_engine import EmbeddingEngine


def main():

    print("\n========== RECORD STRUCTURE TEST ==========")

    # ----------------------------------
    # PART 1: Inspect an existing record
    # ----------------------------------

    client = chromadb.PersistentClient(
        path="data/chroma_db"
    )

    collection = client.get_collection(
        name="setup_test"
    )

    result = collection.get(
        ids=["test_001"],
        include=[
            "documents",
            "metadatas",
            "embeddings"
        ]
    )

    print("\n--- EXISTING CHROMADB RECORD ---")

    print("ID:", result["ids"][0])

    print("Document:", result["documents"][0])

    print("Metadata:", result["metadatas"][0])

    print("Embedding:", result["embeddings"][0])

    print(
        "Embedding dimensions:",
        len(result["embeddings"][0])
    )

    # ----------------------------------
    # PART 2: Generate a real embedding
    # ----------------------------------

    print("\n--- SENTENCE TRANSFORMER EMBEDDING ---")

    embedding_engine = EmbeddingEngine()

    text = "Python is a programming language."

    embedding = embedding_engine.generate_embedding(
        text
    )

    print("Original text:", text)

    print("Embedding dimensions:", len(embedding))

    print("First 5 values:", embedding[:5])

    # ----------------------------------
    # PART 3: Preview a complete record
    # ----------------------------------

    record_preview = {

        "id": "python_chunk_001",

        "document": text,

        "embedding": embedding,

        "metadata": {
            "source": "python.txt",
            "category": "programming",
            "chunk_index": 0
        }

    }

    print("\n--- RECORD PREVIEW ---")

    print("ID:", record_preview["id"])

    print("Document:", record_preview["document"])

    print("Embedding dimensions:", len(record_preview["embedding"]))

    print("Metadata:", record_preview["metadata"])

    print("\n========== TEST COMPLETE ==========")


if __name__ == "__main__":
    main()