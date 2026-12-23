

class Retriever:

    def __init__(self,embedding_engine, vectore_store):

        self.embedding_engine = embedding_engine
        self.vectore_store = vectore_store


    def retrieve(self,query,top_k=3,threshold=None):

        # validate the query

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        # generate query embedding

        query_embedding = self.embedding_engine.generate_embedding(query)

        # serach the vectore store

        results = self.vectore_store.search(
            query_embedding = query_embedding,
            top_k=top_k,
            # threshold=threshold
        )

        # return retrieved chunks

        return results
    

        