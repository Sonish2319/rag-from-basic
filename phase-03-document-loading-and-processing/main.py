# from document_loader import load_txt, load_pdf


# all_documents = []

# # Load TXT
# txt_documents = load_txt("documents/leave-policy.txt")
# all_documents.extend(txt_documents)

# # Load PDF
# pdf_documents = load_pdf("documents/Sonish-Upadhyaya.pdf")
# all_documents.extend(pdf_documents)


# print("TOTAL DOCUMENTS:", len(all_documents))

# for index, document in enumerate(all_documents, start=1):

#     print(f"\nDOCUMENT {index}")

#     print("CONTENT:")
#     print(document["page_content"])

#     print("\nMETADATA:")
#     print(document["metadata"])

#     print("-" * 50)

# from document_loader import load_txt

# from chunker import (
#     fixed_size_chunking,
#     recursive_character_chunking
# )


# document = load_txt("documents/leave-policy.txt")[0]

# text = document["page_content"]


# # Fixed-size chunking
# fixed_chunks = fixed_size_chunking(
#     text,
#     chunk_size=150,
#     overlap=30
# )


# # Recursive chunking
# recursive_chunks = recursive_character_chunking(
#     text,
#     chunk_size=150,
#     overlap=30
# )


# print("\nFIXED-SIZE CHUNKING")
# print("Total chunks:", len(fixed_chunks))

# for index, chunk in enumerate(fixed_chunks, start=1):
#     print(f"\nChunk {index}:")
#     print(chunk)


# print("\n\nRECURSIVE CHUNKING")
# print("Total chunks:", len(recursive_chunks))

# for index, chunk in enumerate(recursive_chunks, start=1):
#     print(f"\nChunk {index}:")
#     print(chunk)

from document_loader import load_txt

from chunker import (
    recursive_character_chunking,
    create_chunk_documents
)


documents = load_txt("documents/leave-policy.txt")

original_document = documents[0]

chunks = recursive_character_chunking(
    original_document["page_content"],
    chunk_size=150,
    overlap=30
)

chunk_documents = create_chunk_documents(
    original_document,
    chunks
)


for document in chunk_documents:

    print("\nCONTENT:")
    print(document["page_content"])

    print("\nMETADATA:")
    print(document["metadata"])

    print("-" * 40)