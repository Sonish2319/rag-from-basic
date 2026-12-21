
import numpy as np

from src.embedding_engine import EmbeddingEngine


engine = EmbeddingEngine()

sentences = [
    "Python is used for artificial intelligence.",
    "Python is popular in machine learning.",
    "I enjoy playing football.",
    "The weather is sunny today."
]

# Generate embeddings
embeddings = engine.generate_embeddings(sentences)


# Cosine similarity function
def cosine_similarity(a, b):

    dot_product = np.dot(a, b)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    return dot_product / (norm_a * norm_b)


# Compare sentences
print("\nSIMILARITY RESULTS\n")

for i in range(len(sentences)):

    for j in range(i + 1, len(sentences)):

        similarity = cosine_similarity(
            embeddings[i],
            embeddings[j]
        )

        print(f"Sentence {i + 1}: {sentences[i]}")
        print(f"Sentence {j + 1}: {sentences[j]}")

        print("Similarity:", round(float(similarity), 4))

        print("-----------------------------")
