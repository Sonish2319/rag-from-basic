def fixed_size_chunking(text, chunk_size=300, overlap=50):

    if chunk_size <=50:
        raise ValueError("chunk size must be positive")

    if overlap< 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >=0 and smaller than chunk_size")

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks



def recursive_character_chunking(
    text,
    chunk_size=300,
    overlap=50,
    separators=None
):

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def split_text(text, separator_index=0):

        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        if separator_index >= len(separators):
            return fixed_size_chunking(
                text,
                chunk_size,
                overlap
            )

        separator = separators[separator_index]

        if separator == "":
            pieces = list(text)
        else:
            pieces = text.split(separator)

        # If this separator cannot split the text,
        # try the next separator.
        if len(pieces) == 1:
            return split_text(text, separator_index + 1)

        results = []
        current = ""

        for piece in pieces:

            if separator:
                candidate = current + separator + piece if current else piece
            else:
                candidate = current + piece

            if len(candidate) <= chunk_size:
                current = candidate

            else:

                if current.strip():
                    results.append(current.strip())

                if len(piece) > chunk_size:
                    results.extend(
                        split_text(piece, separator_index + 1)
                    )
                    current = ""

                else:
                    current = piece

        if current.strip():
            results.append(current.strip())

        return results

    initial_chunks = split_text(text)

    # Add overlap between the resulting chunks
    if overlap == 0:
        return initial_chunks

    final_chunks = []

    for index, chunk in enumerate(initial_chunks):

        if index == 0:
            final_chunks.append(chunk)
            continue

        previous_chunk = initial_chunks[index - 1]

        previous_tail = previous_chunk[-overlap:]

        combined = previous_tail + chunk

        final_chunks.append(combined)

    return final_chunks


def create_chunk_documents(document, chunks):

    chunk_documents = []

    for index, chunk in enumerate(chunks):

        chunk_document = {
            "page_content": chunk,

            "metadata": {
                **document["metadata"],
                "chunk_id": index
            }
        }

        chunk_documents.append(chunk_document)

    return chunk_documents