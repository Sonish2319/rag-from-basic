# import chromadb
# from pathlib import Path

# def main():

#     print("===== ChromaDB setup =========")

#     # databases storage path

#     database_path = Path("data/chroma_db")

#     # initailize persistenet client

#     print("Initialize ChromaDB....")

#     client = chromadb.PersistentClient(   # This initializes a persistent local ChromaDB database. Unlike an in-memory client, this client saves database data to disk and loads it when initialized again.
#         path=str(database_path)
#     )

#     print("ChromaDb initialized successfully")

#     # database heartbeat connection check, The heartbeat() call checks that the client can communicate with the database.

#     heartbeat = client.heartbeat()

#     print("Dtabase heartbeat", heartbeat)

#     collections  = client.list_collections()

#     if collections:

#         for colection in collections:
#             print("-", colection.name)

#     else:
#         print("NO COLLECTION FOUND YET")

#     # Display database location

#     print("\nDatabase location: ", database_path.resolve())

#     print("\n============ SETUP COMPLETE =============")


# if __name__ == "__main__":
#     main()



from pathlib import Path

from src.embedding_engine import EmbeddingEngine
from src.chroma_store import ChromaStore


DOCUMENTS_PATH = Path("documents")


def load_documents():

    documents = []

    for file_path in DOCUMENTS_PATH.glob("*.txt"):

        text = file_path.read_text(
            encoding="utf-8"
        )

        documents.append({
            "filename": file_path.name,
            "source": file_path.stem,
            "content": text
        })

    return documents


def split_into_chunks(text):

    # Simple paragraph-based chunking for this experiment.
    chunks = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    return chunks


def prepare_records(documents):

    all_ids = []
    all_texts = []
    all_metadatas = []

    for document in documents:

        chunks = split_into_chunks(
            document["content"]
        )

        for index, chunk in enumerate(chunks):

            record_id = (
                f"{document['source']}_chunk_{index:03d}"
            )

            metadata = {
                "source": document["filename"],
                "category": document["source"],
                "chunk_index": index
            }

            all_ids.append(record_id)
            all_texts.append(chunk)
            all_metadatas.append(metadata)

    return all_ids, all_texts, all_metadatas


def main():

    print("\n========== DOCUMENT INGESTION ==========")

    # 1. Load documents
    documents = load_documents()

    if not documents:
        print("No .txt documents found in documents/.")
        return

    print(f"\nLoaded {len(documents)} documents.")

    # 2. Prepare chunks and metadata
    ids, texts, metadatas = prepare_records(documents)

    print(f"Prepared {len(texts)} chunks.")

    # 3. Generate embeddings
    embedding_engine = EmbeddingEngine()

    embeddings = embedding_engine.generate_embeddings(
        texts
    )

    print(
        f"Generated {len(embeddings)} embeddings."
    )

    # 4. Initialize ChromaDB
    store = ChromaStore()

    collection = store.create_collection(
        name="knowledge_base",
        distance_metric="cosine"
    )

    # 5. Store records
    store.add_documents(
        collection=collection,
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    # 6. Verify storage
    print("\n========== STORAGE VERIFICATION ==========")

    print("Collection:", collection.name)
    print("Total records:", collection.count())

    # Retrieve a small preview
    result = collection.get(
        limit=3,
        include=[
            "documents",
            "metadatas"
        ]
    )

    for index, record_id in enumerate(result["ids"]):

        print(f"\nRecord {index + 1}")
        print("ID:", record_id)
        print("Document:", result["documents"][index])
        print("Metadata:", result["metadatas"][index])

    print("\n========== INGESTION COMPLETE ==========")


if __name__ == "__main__":
    main()