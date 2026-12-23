# Retrieval pipeline

Suppose a user asks:
How is Python used in artificial intelligence?

Our system needs to:
1. Receive the question.
2. Generate an embedding for the question using all-MiniLM-L6-v2.
3. Search the stored document embeddings using cosine similarity.
4. Rank the chunks by similarity.
5. Return the most relevant chunks.
An important detail: we embed the question, not the entire vector store again.

The document embeddings were generated during indexing. We reuse them.


flow::


![alt text](image-14.png)

Important concepts to understand
1. Indexing and retrieval are separate operations.

Indexing happens when documents are added or updated. Retrieval happens whenever a user asks a question.

2. Query and document embeddings must be compatible.

We use the same all-MiniLM-L6-v2 model for both. Using a different embedding model for the query could produce incompatible vectors.

3. Retrieval does not generate answers.

It only finds relevant information. We still need an LLM to read that information and formulate an answer.

4. Top-K doesn't guarantee relevance.

If you request top_k=3, the system returns up to three highest-scoring chunks, even if all three are poor matches. 

A similarity threshold can help filter weak matches, but needs testing.

# Context Assembly.

# How do we prepare those retrieved chunks so that an LLM can use them to answer the user's question?

That's the responsibility of Context Assembly.

Imagine our retriever returns these three chunks for the question:

User question: "What is Retrieval-Augmented Generation?"

Retrieved chunks:
Chunk 1                 0.89
RAG stands for Retrieval-Augmented Generation. It is an architecture that combines information retrieval with language generation.

Chunk 2                 0.84
Retrieval-Augmented Generation allows an LLM to retrieve external information before generating an answer.

Chunk 3                 0.76
Python is a programming language commonly used for artificial intelligence and machine learning.


There are three issues:
1. Chunk 1 and Chunk 2 contain overlapping information.
2. Chunk 3 is less relevant to the question.
3. The LLM needs clearly structured information, not an unorganized collection of search results.

We need a component to prepare this information.


3. Responsibilities of Context Assembly

Our context assembler will perform four basic operations.

Operation	        Responsibility
Selection	        Choose which retrieved chunks to include
Deduplication	    Remove repeated or identical content
Ordering	        Arrange chunks by relevance
Formatting	        Convert chunks into structured text

A fifth consideration is context size: we should avoid sending more information than the model can reasonably use.

The distinction:
- Retrieved chunks: Results returned by the retriever.
- Assembled context: Selected and formatted information from those results.
- Final prompt: Context combined with instructions and the user's question.

These are three different things.

9. Important RAG concepts

Retrieval	                    Context assembly
Finds relevant chunks	        Prepares retrieved chunks
Uses embedding similarity	    Uses ordering, selection and formatting
Returns search results	        Returns prompt-ready context
Happens first	                Happens after retrieval


# LLM Integration with Ollama

The LLM doesn't directly search our vector store. The retriever handles that. The LLM receives the prepared context and question.

Understand Ollama integration

We already installed the Ollama Python package:
ollama

And our model is:
qwen3:4b

Ollama exposes a local API that our Python application can communicate with.

The basic Python interaction looks like this:

import ollama

response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "What is Python?"
        }
    ]
)

print(response.message.content)

Let's understand the important fields:

Field	                    Purpose
model	                    Specifies which local LLM to use
messages	                Supplies conversation messages
role	                    Identifies the message speaker
content	                    Contains the actual prompt
response.message.content	Contains the generated response

Temperature

Temperature controls the randomness of generation.

Temperature	                General behavior
0.0	                        Very deterministic
0.1	                        Low randomness
0.5	                        More variation
1.0	                        Higher randomness



Suppose the user asks:

What is retrieval augmented generation?

Step	    Component	                        Action
1	        Retriever	                        Receives the question
2	        EmbeddingEngine	                    Converts question into a vector
3	        VectorStore	                        Finds the most similar document chunks
4	        ContextAssembler	                Organizes retrieved chunks
5	        ContextAssembler	                Builds the final prompt
6	        LLMEngine	                        Sends prompt to Qwen
7	        Qwen	                            Generates the answer
8	        Application	                        Displays the answer

Important concept: Does RAG eliminate hallucinations?  => No.

Even though we provide retrieved context, an LLM can still:
- Misinterpret retrieved information.
- Generate unsupported details.
- Ignore relevant information.
- Combine unrelated information incorrectly.

Our prompt instructs Qwen to answer using the provided context and admit when information is insufficient. This helps, but does not guarantee factual accuracy.

# Understand the complete project architecture

We now have two separate entry points.

![alt text](image-15.png)
![alt text](image-16.png)

This separation is important.

You shouldn't need to re-embed all your documents every time someone asks a question.

The indexing pipeline updates the knowledge base. The query pipeline uses the existing knowledge base.

