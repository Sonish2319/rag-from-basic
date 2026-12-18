import json
from pathlib import Path
import numpy as np


class MiniVectorStore:

    def __init__(self, storage_path="data"):

        self.storage_path = Path(storage_path)

        self.storage_path.mkdir(
            parents=True,
            exist_ok=True
        )

        self.vectors = []
        self.documents = []


    def add(self, document, embedding):

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        )

        if embedding.ndim !=1:
            raise ValueError("Embedding must be one-dimensional")

        if self.vectors:
            if embedding.shape[0] != self.vectors[0].shape[0]:
                raise ValueError(
                "Embedding dimensions do not match"
            )

        record_id = len(self.documents)

        document["id"] = record_id

        self.documents.append(document)

        self.vectors.append(embedding)

    def save(self):

        vectors = np.array(
            self.vectors,
            dtype=np.float32
        )

        np.save(
            self.storage_path / "vectors.npy", vectors
        )

        with open(
            self.storage_path / "documents.json","w",encoding="utf-8") as f:

            json.dump(
                self.documents,f,indent=4,ensure_ascii=False
        )

    def load(self):

        vector_file = self.storage_path / "vectors.npy"

        document_file = self.storage_path / "documents.json"

        if not vector_file.exists():
            raise FileNotFoundError(
                "Vector file not found"
            )

        if not document_file.exists():
            raise FileNotFoundError(
                "Document file not found"
            )

        self.vectors = np.load(vector_file)

        with open(
            document_file,
            "r",
            encoding="utf-8"
        ) as f:

            self.documents = json.load(f)


    def search(self, query_embedding, top_k=3):

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim != 1:
            raise ValueError(
                "Query embedding must be one-dimensional"
            )

        if len(self.vectors) == 0:
            return []

        vectors = np.array(self.vectors)

        if query_embedding.shape[0] != vectors.shape[1]:
            raise ValueError(
                "Query embedding dimensions do not match"
            )

        # Calculate dot products
        dot_products = np.dot(
            vectors,
            query_embedding
        )

        # Calculate vector magnitudes
        vector_norms = np.linalg.norm(
            vectors,
            axis=1
        )

        query_norm = np.linalg.norm(
            query_embedding
        )

        if query_norm == 0 or np.any(vector_norms == 0):
            raise ValueError(
                "Cannot calculate cosine similarity for zero vectors"
            )

        # Calculate cosine similarity
        similarities = dot_products / (
            vector_norms * query_norm
        )

        # Get top matching indexes
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []

        for index in top_indices:

            results.append({
                "document": self.documents[index],
                "similarity": float(similarities[index])
            })

        return results



