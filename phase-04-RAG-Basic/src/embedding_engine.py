from sentence_transformers import SentenceTransformer

class EmbeddingEngine:

    def __init__(self, model_name="all-MiniLM-L6-v2"):

        print(f"loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        self.model_name = model_name

        self.dimension = self.model.get_embedding_dimension()

        print("Embedding model loaded successfully!")

        print("Embedding dimensions:", self.dimension)

        
    def generate_embedding(self,text):

        embedding = self.model.encode(text)

        return embedding

    def generate_embeddings(self, texts):

        embeddings = self.model.encode(texts)

        return embeddings
         

