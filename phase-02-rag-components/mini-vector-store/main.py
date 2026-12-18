
from pathlib import Path

from sentence_transformers import SentenceTransformer
from vector_store import MiniVectorStore


# Find project directory
BASE_DIR = Path(__file__).resolve().parent


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Read knowledge file
file_path = BASE_DIR / "documents" / "knowledge.txt"

text = file_path.read_text(encoding="utf-8")


# Split into non-empty paragraphs
paragraphs = [
    paragraph.strip()
    for paragraph in text.split("\n\n")
    if paragraph.strip()
]


# Create document records
documents = []

for index, paragraph in enumerate(paragraphs):

    documents.append({
        "page_content": paragraph,
        "metadata": {
            "source": file_path.name,
            "chunk_id": index
        }
    })


# Generate embeddings
texts = [
    document["page_content"]
    for document in documents
]

embeddings = model.encode(
    texts,
    convert_to_numpy=True
)


# Create vector store
store = MiniVectorStore(BASE_DIR / "data")


# Add records to vector store
for document, embedding in zip(documents, embeddings):

    store.add(document, embedding)


# Save to disk
store.save()


print("Documents stored:", len(documents))
print("Embedding dimensions:", embeddings.shape[1])
print("Vector store saved successfully.")
