from pathlib import Path

def load_documents(directory):

    documents = []

    directory_path = Path(directory)

    if not directory_path.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    # find all txt files
    # glob("*.txt") => Finds files ending in .txt inside the specified directory.

    files = directory_path.glob("*.txt")


    for file_path in files:

        content = file_path.read_text(
            encoding="utf-8"
        )


        if not content.strip():
            continue

        document = {
            "content": content,
            "metadata": {
                "source": file_path.name,
                "file_path": str(file_path)
            }
        }

        documents.append(document)

    return documents
