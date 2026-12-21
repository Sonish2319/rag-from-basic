from sentence_transformers import SentenceTransformer


# Load model

model = SentenceTransformer("all-MiniLM-L6-v2")

# Example sentence
text = "Python is widely used in artificial intelligence."

embedding = model.encode(text)

print("Embedding generated suceessfully")

print("Embedding dimension", len(embedding))

print("First 10 values")

print(embedding[:10])