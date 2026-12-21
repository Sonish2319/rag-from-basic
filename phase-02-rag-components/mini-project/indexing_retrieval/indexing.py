from sentence_transformers import SentenceTransformer
from vector_store import MiniVectorStore

MODEL_NAME = "all-MiniLM-L6-v2"
SOURCE  = "knowledge.txt"


def load_documents():
    with open(
        f"documents/{SOURCE}",
        "r",
        encoding="utf-8"
    ) as file:

        text =  file.read()

# This is called a list comprehension.

        paragraphs = [
            paragraph.strip()
            for paragraph in text.split("\n\n")
            if paragraph.strip() # It removes unnecessary spaces and newlines from the beginning and end of a string.
        ]

        documents = []

        for chunk_id, paragraph in enumerate(paragraphs):
 # But what if we also want the paragraph's position or ID? we use enumerate
 # ex: 
 # 0 Python is easy.
#  1 Python supports OOP.
#  2 Machine learning uses data.
# so
# chunk_id = paragraph number (index).
# paragraph = actual paragraph text.

            documents.append({
                "content": paragraph,
                "metadata": {
                    "source": SOURCE,
                    "chunk_id": chunk_id
                }
            })

        return documents

def index_document():
    print("Loading embeding model....")

    model = SentenceTransformer(MODEL_NAME)

    print("lODAING documents.....")

    documents = load_documents()

    texts = [
        document["content"] 
        for document in documents
    ]

    print("Generating embeddings.....")
    embeddings = model.encode(texts)

    print("Storing documents and embeddings ....")

    store = MiniVectorStore()


    """
    # The zip() function combines corresponding elements from two lists.

        documents = ["Document A", "Document B", "Document C"]

        embeddings = [
                        [0.1, 0.2],
                        [0.3, 0.4],
                        [0.5, 0.6]
                    ]

    When you write:

    python
    zip(documents, embeddings)
    It pairs them like this:

    text
    Document A → [0.1, 0.2]
    Document B → [0.3, 0.4]
    Document C → [0.5, 0.6]
        
    """

    for document, embedding in zip(documents,embeddings):
        store.add(document,embedding)

    store.save()

    print(f"Indexed {len(documents)} chunks successfully.")


if __name__ == "__main__":
    index_document()
