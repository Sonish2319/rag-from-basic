import chromadb
from pathlib import Path


class ChromaStore:

    def __init__(self,database_path="data/chroma_db"):

        self.client = chromadb.PersistentClient(
            path=str(Path(database_path))
        )

    def create_collection(
            self,
            name,
            distance_metric="cosine"
    ):

        supported_metrics = ["cosine", "l2", "ip"]

        if distance_metric not in supported_metrics:
            raise ValueError(f"Unsupported distance metric: {distance_metric}")

        collection = self.client.get_or_create_collection(
            name=name,
            metadata={
                "hnsw:space": distance_metric,
                "description":f"Collection for {name}"
            }
        )

        return collection

    def get_collection(self, name):

        return self.client.get_collection(
            name=name
        )

    def list_collections(self):
        return self.client.list_collections()

    def delete_collection(self, name):

        self.client.delete_collection(
            name=name
        )

    def add_documents(
            self,
            collection,
            ids,
            documents,
            embeddings,
            metadatas
    ):

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Stored {len(ids)} records successfully!")