class Retriever:

    def __init__(
        self,
        collection,
        embedding_engine
    ):

        self.collection = collection
        self.embedding_engine = embedding_engine

    def search(self, query, top_k=3):

        # 1. Validate query
        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        # 2. Check whether collection has records
        total_records = self.collection.count()

        if total_records == 0:
            print("Collection is empty.")
            return None

        # 3. Prevent requesting more results than available
        top_k = min(top_k, total_records)

        # 4. Generate query embedding
        query_embedding = (
            self.embedding_engine.generate_embedding(query)
        )

        # 5. Search ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        return results