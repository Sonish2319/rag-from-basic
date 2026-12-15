import numpy as np

A = np.array([1, 0])
B = np.array([0.9, 0.1])
C = np.array([0, 1])

# Dot product
print("Dot Product:", np.dot(A, B))

# Euclidean distance
print("Euclidean Distance:", np.linalg.norm(A - B))

# Cosine similarity
cosine_similarity = np.dot(A, B) / (
    np.linalg.norm(A) * np.linalg.norm(B)
)

print("Cosine Similarity:", cosine_similarity)