# Document Loading and Processing

-> A RAG system needs knowledge sources. These might be PDFs, Word documents, websites, text files, databases, or other data sources.
-> We need to load those sources, extract their content, clean it, and prepare it for the next stage: chunking.

Q. Where does document loading fit in RAG?

Indexing Pipeline

![alt text](image-6.png)


# Q. What is document loading ?

-> Document loading is the process of reading information from a source and converting it into a format that our application can work with.

Imagine you have these files:

- company-policy.pdf
- PDF document
- employee-handbook.docx
- Word document
- faq.txt
- Plain text file
- company-website
- Website / HTML

The challenge is that these sources have different internal structures.

For example:
- A PDF contains pages and may contain tables, images, and text.
- A DOCX contains paragraphs, headings, tables, and other elements.
- HTML contains tags, scripts, navigation, and page content.
- A database contains structured records and columns.
- A plain text file contains text without much formatting information.
We need a way to extract useful content from each source.

That's the job of a document loader.

The loader does not necessarily understand the meaning of the policy. Its primary responsibility is to retrieve and extract content.

That distinction is important:
- Loading: Get content out of the source.
- Processing: Prepare the extracted content.
- Chunking: Divide content into manageable pieces.
- Embedding: Convert pieces into vectors.


Different document sources
Let's categorize common sources used in RAG applications.

Source	                    Typical extraction method
PDF	                        PyMuPDF, pypdf
DOCX	                    python-docx
TXT	                        Python file handling
HTML	                    BeautifulSoup
Website	                    HTTP client + HTML parser
CSV	                        Python CSV or pandas
JSON	                    Python JSON parser
Database	                SQL queries / database connectors


What is a Document object?

This is one of the most important concepts to understand before we introduce LangChain.
When a loader extracts text, we generally don't want to store only a long string.

We also want information about where that text came from.

A common document representation contains two things:
1. page_content — the actual extracted text.
2. metadata — information describing the source.

Ex::

document = {
    "page_content": """
        Employees receive 24 days of annual leave.
        Employees receive 15 days of sick leave.
    """,

    "metadata": {
        "source": "company-policy.pdf",
        "page": 1,
        "category": "HR Policy"
    }
}


Structure ::

Document object
page_content
"Employees receive 24 days of annual leave. Employees receive 15 days of sick leave."

metadata

Field	    Value
source	    company-policy.pdf
page	    1
category	HR Policy


Why is metadata important?

Imagine a user asks:
How many annual leave days do employees receive?

Your RAG system retrieves a chunk containing the answer.
Without metadata, you may know the answer but not where it came from.
With metadata, you can identify the original document and page.
You can also use metadata to filter retrieval.


Other useful metadata fields include:
- source
- page
- document_id
- author
- created_at
- department
- file_type
- section


# Document loading vs text extraction
These terms are related, but they are not exactly the same.

Consider a PDF with 10 pages.

A PDF extraction library may extract the text from each page separately.
The loader then organizes the extracted content into document objects.

Conceptually :

company-policy.pdf
        |
        v
    PDF Parser
        |
        v
   Extract text
        |
        +------ Page 1 text
        |
        +------ Page 2 text
        |
        +------ Page 3 text
        |
        v
  Document objects


Ex: 

documents = [
    {
        "page_content": "Employees receive 24 days of annual leave.",
        "metadata": {
            "source": "company-policy.pdf",
            "page": 1
        }
    },
    {
        "page_content": "Employees receive 15 days of sick leave.",
        "metadata": {
            "source": "company-policy.pdf",
            "page": 2
        }
    }
]



# Chunking Strategies

Q. How do we divide large documents into smaller pieces without losing important information?

This process is called chunking.
Chunking has a significant impact on retrieval quality. Even with a powerful embedding model and vector database, poor chunking can produce poor RAG results.

What is chunking?
Chunking is the process of dividing a large document into smaller pieces of text called chunks.
Imagine we have a document containing 10,000 words.
Instead of generating one embedding for the entire document, we divide it into smaller sections.

Ex::

![alt text](image-7.png)

Now we have smaller pieces that can be independently embedded and retrieved.

Like:

Original document
       |
       v
    Chunking
       |
       +---- Chunk 1
       |
       +---- Chunk 2
       |
       +---- Chunk 3
       |
       +---- Chunk 4
       |
       v
 Embedding generation
       |
       v
   Vector storage


Each chunk generally receives its own embedding.
This allows the retrieval system to find specific sections instead of retrieving an entire large document.

Why do we need chunking?
1. Better retrieval precision
2. Context window management
3. Lower processing costs
4. Better source tracking -> We can attach metadata to each chunk, Ex::

                        {
                            "page_content": "Employees receive 24 days of annual leave.",
                            "metadata": {
                                "source": "leave-policy.pdf",
                                "page": 3,
                                "chunk_id": 12
                            }
                        }



# Chunk size

Chunk size determines how much text goes into each chunk.

For example, imagine a 1,000-token document.

We could divide it into:
Strategy	Number of chunks
100 tokens per chunk	10
200 tokens per chunk	5
500 tokens per chunk	2

These counts assume no overlap and exact divisibility.

# Chunk overlap

Chunk overlap means repeating some text from the end of one chunk at the beginning of the next.

Ex::

With overlap
Chunk 1
Employees can carry forward unused annual leave.

Chunk 2
...unused annual leave up to 5 days per year.

# Why use overlap?
- Preserve context between chunks.
- Reduce information loss at boundaries.
- Keep related phrases together.
- Improve retrieval for information spanning adjacent sections.

Can overlap be too large?
Yes.

If chunk size is 500 and overlap is 400, consecutive chunks repeat most of their content.

This creates:
- More embeddings.
- More storage.
- More duplicate retrieval results.
- Increased processing cost.
A starting experiment might use 10–20% overlap, but you should evaluate it against your documents and queries.


# Different chunking strategies

Strategy 1 — Fixed-size chunking

This is the simplest strategy.
We split text into chunks based on a fixed number of characters or tokens.

For example:
Original text:
ABCDEFGHIJKLMNOPQRSTUVWXYZ

Chunk size = 10
Overlap = 0

Chunk 1: ABCDEFGHIJ
Chunk 2: KLMNOPQRST
Chunk 3: UVWXYZ


Strategy 2 — Sentence-based chunking

Instead of splitting at an arbitrary character count, we split text into sentences.

Example:
Sentence 1:
Employees receive 24 days of annual leave.

Sentence 2:
Employees receive 15 days of sick leave.

Sentence 3:
Employees can carry forward up to 5 days.

We can combine multiple sentences into each chunk.

For example:
Chunk 1:
Sentence 1 + Sentence 2

Chunk 2:
Sentence 3



Strategy 3 — Paragraph-based chunking
Here, we use paragraphs as natural boundaries.

Example:
Paragraph 1:
Employees receive 24 days of annual leave
per year.

Paragraph 2:
Employees receive 15 days of sick leave
per year.

Paragraph 3:
Employees can carry forward up to 5 days
of unused annual leave.

We can treat each paragraph as a chunk or combine adjacent paragraphs.


Strategy 4 — Recursive character chunking

This is a commonly used approach in practical RAG systems.

Instead of blindly splitting text at a fixed character count, recursive chunking tries a sequence of separators.

For example:
1. Paragraph boundary: \n\n
2. Line boundary: \n
3. Sentence-like boundary: .
4. Word boundary:
5. Individual character, as a last resort.

The objective is to keep larger, meaningful text units together whenever possible.

Example
Original text:
Annual Leave
Employees receive 24 days of annual leave.

Sick Leave
Employees receive 15 days of sick leave.


Suppose our target chunk size is small.
The algorithm first attempts paragraph-level splitting.
If a paragraph is too large, it tries smaller separators.

![alt text](image-8.png)



Strategy 5 — Semantic chunking

This strategy goes a step further.

Instead of relying primarily on fixed lengths or separators, semantic chunking attempts to group text based on meaning.

Imagine these sentences:
1. Employees receive 24 days of annual leave.

2. Unused annual leave can be carried forward
   up to 5 days.

3. The company uses PostgreSQL for its database.

4. PostgreSQL supports relational data storage.


The first two sentences are about leave policy.
The last two are about databases.

Semantic chunking tries to identify those changes in subject matter and create meaningful groups.

A typical semantic chunking approach:
1. Split a document into sentences.
2. Generate an embedding for each sentence.
3. Compare embeddings of neighboring sentences.
4. Detect significant semantic changes.
5. Create chunk boundaries at those changes.


An important concept: Chunking and embedding are connected

Original document
       |
       v
    Chunking
       |
       +---- Chunk 1
       |        |
       |        v
       |    Embedding 1
       |
       +---- Chunk 2
       |        |
       |        v
       |    Embedding 2
       |
       +---- Chunk 3
                |
                v
            Embedding 3


A crucial rule:

The chunking configuration used during indexing determines the units of information available for retrieval.
You cannot expect the retrieval system to return a focused chunk if your indexing pipeline never created one.