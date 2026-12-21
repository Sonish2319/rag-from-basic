
from src.document_loader import load_documents
from src.text_processor import clean_text
from src.chunker import chunk_documents
from src.embedding_engine import EmbeddingEngine
from src.vector_store import VectorStore


def main():

    # ----------------------------------
    # 1. Load documents
    # ----------------------------------

    documents = load_documents("documents")

    print(f"\nDocuments loaded: {len(documents)}")

    # ----------------------------------
    # 2. Clean documents
    # ----------------------------------

    processed_documents = []

    for document in documents:

        cleaned_content = clean_text(
            document["content"]
        )

        processed_documents.append({
            "content": cleaned_content,
            "metadata": document["metadata"]
        })

    # ----------------------------------
    # 3. Generate chunks
    # ----------------------------------

    chunks = chunk_documents(
        processed_documents,
        chunk_size=200,
        overlap=40
    )

    print(f"Total chunks: {len(chunks)}")

    # ----------------------------------
    # 4. Generate embeddings
    # ----------------------------------

    embedding_engine = EmbeddingEngine()

    chunk_texts = [
        chunk["content"]
        for chunk in chunks
    ]

    embeddings = embedding_engine.generate_embeddings(
        chunk_texts
    )

    # ----------------------------------
    # 5. Associate chunks and vectors
    # ----------------------------------

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):

        embedded_chunks.append({
            "id": chunk["id"],
            "content": chunk["content"],
            "metadata": chunk["metadata"],
            "embedding": embedding.tolist()
        })

    # ----------------------------------
    # 6. Initialize vector store
    # ----------------------------------

    vector_store = VectorStore(
        dimension=embedding_engine.dimension,
        model_name=embedding_engine.model_name
    )

    # ----------------------------------
    # 7. Add embedded chunks
    # ----------------------------------

    vector_store.add(embedded_chunks)

    print(
        "\nTotal records in vector store:",
        vector_store.count()
    )

    # ----------------------------------
    # 8. Save vector store
    # ----------------------------------

    vector_store.save()


if __name__ == "__main__":
    main()
