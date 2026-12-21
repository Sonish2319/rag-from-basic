

def chunk_document(document, chunk_size=200, overlap=50):

    text = document["content"]

    metadata = document["metadata"]

    if not isinstance(text, str):
        raise TypeError("Document content must be string")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []

    step = chunk_size - overlap

    start = 0

    chunk_index = 0

    while start < len(text):

        end = start + chunk_size

        chunk_text = text[start:end].strip()

        if chunk_text:

            chunk = {
                "id": f"{metadata['source']}_chunk_{chunk_index}",
                "content": chunk_text,
                "metadata": {
                    **metadata,
                    "chunk_index": chunk_index,
                    "start_char": start,
                    "end_char": min(end, len(text))
                }
            }

            chunks.append(chunk)

            chunk_index += 1

        start += step

    return chunks


def chunk_documents(documents, chunk_size=500, overlap=50):
    """
    Split multiple documents into chunks.
    """

    all_chunks = []

    for document in documents:

        document_chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            overlap=overlap
        )

        all_chunks.extend(document_chunks)

    return all_chunks