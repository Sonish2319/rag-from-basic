
from src.document_loader import load_documents
from src.text_processor import clean_text
from src.chunker import chunk_documents
from src.embedding_engine import EmbeddingEngine
from src.vector_store import VectorStore


def main():

    print("\n========== BASIC RAG ENGINE ==========\n")

    # ----------------------------------
    # 1. Load documents
    # ----------------------------------

    print("[1/8] Loading documents...")

    documents = load_documents("documents")

    print(f"Documents loaded: {len(documents)}")

    if not documents:
        print("No documents found. Exiting.")
        return

    # ----------------------------------
    # 2. Clean documents
    # ----------------------------------

    print("\n[2/8] Cleaning documents...")

    processed_documents = []

    for document in documents:

        cleaned_content = clean_text(
            document["content"]
        )

        # Skip documents that become empty
        if not cleaned_content:
            continue

        processed_documents.append({
            "content": cleaned_content,
            "metadata": document["metadata"]
        })

    print(
        f"Documents after cleaning: {len(processed_documents)}"
    )

    if not processed_documents:
        print("No valid documents available. Exiting.")
        return

    # ----------------------------------
    # 3. Generate chunks
    # ----------------------------------

    print("\n[3/8] Generating chunks...")

    chunks = chunk_documents(
        processed_documents,
        chunk_size=200,
        overlap=40
    )

    print(f"Total chunks generated: {len(chunks)}")

    if not chunks:
        print("No chunks generated. Exiting.")
        return

    # ----------------------------------
    # 4. Generate embeddings
    # ----------------------------------

    print("\n[4/8] Generating embeddings...")

    embedding_engine = EmbeddingEngine()

    chunk_texts = [
        chunk["content"]
        for chunk in chunks
    ]

    embeddings = embedding_engine.generate_embeddings(
        chunk_texts
    )

    print(f"Embeddings generated: {len(embeddings)}")

    # ----------------------------------
    # 5. Associate chunks and vectors
    # ----------------------------------

    print("\n[5/8] Preparing embedded chunks...")

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):

        embedded_chunks.append({
            "id": chunk["id"],
            "content": chunk["content"],
            "metadata": chunk["metadata"],
            "embedding": embedding.tolist()
        })

    print(
        f"Embedded chunks prepared: {len(embedded_chunks)}"
    )

    # ----------------------------------
    # 6. Initialize vector store
    # ----------------------------------

    print("\n[6/8] Initializing vector store...")

    vector_store = VectorStore(
        dimension=embedding_engine.dimension,
        model_name=embedding_engine.model_name
    )

    # Load existing records before adding new ones
    vector_store.load()

    existing_count = vector_store.count()

    print(f"Existing records: {existing_count}")

    # ----------------------------------
    # 7. Add embedded chunks
    # ----------------------------------

    print("\n[7/8] Adding embedded chunks...")

    vector_store.add(embedded_chunks)

    final_count = vector_store.count()

    added_count = final_count - existing_count

    print(f"New records added: {added_count}")
    print(f"Total records in vector store: {final_count}")

    # ----------------------------------
    # 8. Save vector store
    # ----------------------------------

    print("\n[8/8] Saving vector store...")

    vector_store.save()

    print("\n========== INDEXING COMPLETE ==========")


if __name__ == "__main__":
    main()
