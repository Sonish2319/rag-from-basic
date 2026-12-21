
import json
from pathlib import Path

import numpy as np


class VectorStore:

    def __init__(
        self,
        dimension,
        model_name,
        storage_path="data/vector_store.json"
    ):

        self.dimension = dimension
        self.model_name = model_name

        self.storage_path = Path(storage_path)

        # In-memory records
        self.records = []


    def add(self, embedded_chunks):
        """
        Add embedded document chunks to the vector store.
        """

        existing_ids = {
            record["id"]
            for record in self.records
        }

        for chunk in embedded_chunks:

            embedding = np.asarray(
                chunk["embedding"],
                dtype=np.float32
            )

            if len(embedding) != self.dimension:
                raise ValueError(
                    f"Expected {self.dimension} dimensions, "
                    f"received {len(embedding)}"
                )

            if chunk["id"] in existing_ids:
                continue

            record = {
                "id": chunk["id"],
                "content": chunk["content"],
                "metadata": chunk["metadata"],
                "embedding": embedding.tolist()
            }

            self.records.append(record)

            existing_ids.add(chunk["id"])


    def save(self):
        """
        Persist vector store records to JSON.
        """

        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "records": self.records
        }

        with open(
            self.storage_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4
            )

        print(
            f"Vector store saved: {self.storage_path}"
        )


    def load(self):
        """
        Load previously saved records from JSON.
        """

        if not self.storage_path.exists():

            print("No existing vector store found.")

            return

        with open(
            self.storage_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if data["model_name"] != self.model_name:
            raise ValueError(
                "Embedding model mismatch!"
            )

        if data["dimension"] != self.dimension:
            raise ValueError(
                "Embedding dimension mismatch!"
            )

        self.records = data["records"]

        print(
            f"Loaded {len(self.records)} records."
        )


    def count(self):
        """
        Return the number of stored records.
        """

        return len(self.records)


    def cosine_similarity(self, vector_a, vector_b):
        """
        Calculate cosine similarity between two vectors.
        """

        vector_a = np.asarray(vector_a, dtype=np.float32)
        vector_b = np.asarray(vector_b, dtype=np.float32)

        dot_product = np.dot(vector_a, vector_b)

        norm_a = np.linalg.norm(vector_a)
        norm_b = np.linalg.norm(vector_b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = dot_product / (norm_a * norm_b)

        return float(similarity)

    
    def search(self, query_embedding, top_k=3):
        """
        Search stored vectors using cosine similarity.

        Returns the Top-K most similar records.
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not self.records:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim != 1:
            raise ValueError("Query embedding must be one-dimensional")

        if len(query_embedding) != self.dimension:
            raise ValueError(
                f"Expected query dimension {self.dimension}, "
                f"received {len(query_embedding)}"
            )

        if np.linalg.norm(query_embedding) == 0:
            raise ValueError("Query embedding cannot be a zero vector")

        results = []

        for record in self.records:

            stored_embedding = np.asarray(
                record["embedding"],
                dtype=np.float32
            )

            similarity = self.cosine_similarity(
                query_embedding,
                stored_embedding
            )

            result = {
                "id": record["id"],
                "content": record["content"],
                "metadata": record["metadata"],
                "similarity": similarity
            }

            results.append(result)

        # Sort by similarity, highest first
        results.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        # Return Top-K
        return results[:top_k]

