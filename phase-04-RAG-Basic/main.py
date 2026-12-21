from src.document_loader import load_documents
from src.text_processor import clean_text

def main():

    documents = load_documents("documents")

    print(f"\nTotal documents loaded: {len(documents)}")

    proceessed_documents = []

    for document in documents:

        cleaned_content = clean_text(document["content"])

        # preserve the original metadata

        proceessed_document = {
            "content":cleaned_content,
            "metadata": document["metadata"]
        }

        proceessed_documents.append(proceessed_document)

    print(
        f"Total documents processed: "
        f"{len(proceessed_documents)}"
    )

    for index, document in enumerate(proceessed_documents, start=1):
         
        print(f"\n--- Document {index} ---")

        print("Source: ", document["metadata"]["source"])

        print("Content: ")

        print(document["content"])

if __name__ == "__main__":
    main()

    
