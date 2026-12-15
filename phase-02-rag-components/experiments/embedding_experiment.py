# from sentence_transformers import SentenceTransformer


# # Load a pretrained embedding model

# model = SentenceTransformer("all-MiniLM-L6-v2")

# # print("Embedding model loaded successfullly")
# # single text
# text = "Python is a programming language."


# # multiple sentences

# sentences = [
#     "Python is a programming language.",
#     "Developers use Python to build applications.",
#     "MySQL is a relational database.",
#     "The weather is sunny today."
# ]

# #Generate embedding

# embeddings = model.encode(sentences)

# # print("Original Text: ")
# # print(text)

# # print("\nEmbedding: ")
# # print(embedding)

# # print("\nEmbedding dimensions:")
# # print(len(embedding))

# print(embeddings)

# print("=================================================")
# print("Number of sentences:", len(sentences))
# print("Embedding shape:", embeddings.shape)

# for sentence, embedding in zip(sentences, embeddings):
#     print("\nText:", sentence)
#     print("Vector dimensions:", len(embedding))



from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Python is a programming language.",
    "Developers use Python to build applications.",
    "The weather is sunny today."
]

embeddings = model.encode(sentences, convert_to_tensor=True)

# Compare sentence 1 with the other sentences
similarities = util.cos_sim(
    embeddings[0],
    embeddings
)

for sentence, score in zip(sentences, similarities[0]):
    print(f"{score.item():.4f} - {sentence}")
