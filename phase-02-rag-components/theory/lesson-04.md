# Core RAG Components: Tokens, Embeddings, and Similarity

> **Big idea:** Text is converted into tokens for model processing. Embedding models represent text as vectors, and vector similarity helps a RAG system find relevant passages.


## 1. Tokens and tokenization

A **token** is a unit of text that a language model processes. Depending on the tokenizer, a token may represent:

- A whole word.
- Part of a word.
- Punctuation.
- Whitespace or another text pattern.

For example, the sentence:

```text
I love programming.
```

Might be split into tokens resembling:

```text
["I", " love", " programming", "."]
```

This is only an illustration. The exact tokens depend on the tokenizer and its vocabulary.

### Why do LLMs use tokens?

Models process numerical representations rather than raw text directly. A tokenizer maps text to tokens, then maps each token to an integer ID from the model's vocabulary:

```text
Input text
    "I love programming."
             |
             v
         Tokenizer
             |
             v
Tokens:    ["I", " love", " programming", "."]
Token IDs: [40, 3021, 12345, 13]  (illustrative only)
             |
             v
       Model processing
```

Token IDs are identifiers, not measurements of meaning. For example, ID `40` is not "more meaningful" than ID `13`.

Tokenization approaches include Byte Pair Encoding (BPE), WordPiece, and Unigram. SentencePiece is a tokenizer implementation that supports approaches such as BPE and Unigram.

### Why tokens matter in RAG

Token counts affect several parts of a RAG application:

1. **Chunking:** Documents are often split by token count because model context limits are measured in tokens. For example, a design might target 500 tokens per chunk with 50 tokens of overlap.
2. **Context limits:** The instructions, conversation, retrieved passages, and generated response all use part of the model's context window.
3. **Cost and performance:** Hosted model APIs often price usage by tokens. With local models, larger inputs can require more memory and take longer to process.

Word count and token count are different. The sentence "Artificial intelligence is transforming software development." has six words, but its token count depends on the tokenizer. A rough tokens-per-word estimate can be useful for quick planning, but is unreliable for technical text, code, names, and many languages. Use the model's tokenizer when an accurate count matters.

## 2. Embeddings and embedding models

Tokenization turns text into model-readable pieces. **Embedding** turns input into a numerical vector that can be compared with other vectors.

An embedding is a numerical representation designed to capture useful features or relationships. A text embedding model produces a vector for a piece of text. For example:

```text
Text: Python is a programming language.

Illustrative embedding:
[0.21, -0.45, 0.87, 0.12, -0.33, 0.56, ...]
```

The numbers are not a human-readable definition. A useful embedding model tends to place texts with related meanings near one another according to an appropriate comparison method.

Embeddings do not literally understand language as a person does. They are learned numerical representations, and their usefulness depends on the model, its training, and the task.

### Why RAG uses embeddings

Suppose a knowledge base contains:

| Document | Text |
|---|---|
| 1 | Python is a popular programming language. |
| 2 | MySQL is a relational database management system. |
| 3 | Developers use Python to create web applications. |

A user asks, "What language can developers use to build web applications?" The most relevant documents may not repeat every word in the question. A keyword-only search could miss a useful passage, while an embedding model can help find passages with related meaning.

The application embeds the query and compares it with the stored document embeddings:

```text
User question
      |
      v
Embedding model
      |
      v
Query vector
      |
      v
Compare with document vectors
      |
      +---- Document 1: relevant
      +---- Document 2: less relevant
      +---- Document 3: highly relevant
```

Embedding search is one retrieval approach. Systems can also use keyword search, metadata filters, or a combination of methods.

### How an embedding model creates a text vector

The exact architecture varies, but a typical text-embedding process looks like this:

1. **Tokenization:** Convert the input text into tokens and token IDs.
2. **Neural network processing:** Process token representations through learned layers, often using a Transformer.
3. **Combine token representations:** Use a method such as mean pooling, a special classification token, or a model-specific pooling layer to produce one representation for the input.
4. **Project or normalize (if applicable):** Some models apply additional layers or normalization.
5. **Produce the embedding:** Return a fixed-size vector for the input.

```text
"Python is a programming language."
                 |
                 v
        Embedding model
                 |
                 v
 [0.21, -0.45, 0.87, 0.12, ...]
```

Not every embedding model uses the same steps or pooling strategy. For details, consult the specific model's documentation.

### Embedding dimensions

An embedding's **dimension** is the number of values in its vector:

```text
[0.21, -0.45, 0.87]                  -> 3 dimensions
[0.21, -0.45, 0.87, 0.12, -0.33]    -> 5 dimensions
```

If a document embedding has 384 values, a query embedding used with it must have the same size and belong to a compatible vector space. Otherwise, operations such as cosine similarity or a dot product cannot compare them as intended.

More dimensions do not automatically mean better retrieval. Model quality, training data, domain fit, and retrieval configuration also matter.

## 3. Token embeddings and text embeddings

These terms describe different levels of representation:

| Representation | What it represents | Typical shape |
|---|---|---|
| **Token embedding** | An individual token's learned vector representation inside a model. Transformer layers can further contextualize these representations using surrounding tokens. | One vector per token |
| **Text embedding** | A representation of a larger input, such as a sentence or passage, produced by an embedding model. | Commonly one fixed-size vector per input |

For example, an LLM processes `"Python is powerful"` as a sequence of tokens. Its internal network maintains token-level representations as it processes that sequence. A text-embedding model can combine information from the sequence into one vector for the whole sentence:

```text
LLM token-level representations:
"Python is powerful"
 Python -> vector 1
 is     -> vector 2
 powerful -> vector 3

Text embedding:
"Python is powerful" -> one vector for the input
```

This is a useful conceptual distinction; model architectures differ, and some tasks produce more than one embedding. Token-level vectors and text embeddings should not be assumed to share the same vector space or be directly comparable.

### What is an embedding model?

An **embedding model** converts input, such as text, into vector representations. For RAG, the document passages and user queries need embeddings that are compatible with one another.

Examples of tools and model sources include:

- **Sentence Transformers:** A Python library with pretrained sentence- and text-embedding models.
- **Hugging Face:** A platform that hosts many embedding models.
- **Ollama:** Can run supported embedding models locally.

These are different kinds of tools and sources; choose a specific model that suits the task, language, and deployment environment.

## 4. Vectors and vector spaces

A **vector** is an ordered list of numbers. For example:

```text
vector_a = [0.2, 0.5, 0.8]
vector_b = [0.3, 0.4, 0.9]
```

Each has three dimensions. In three dimensions, a vector can be drawn as a point relative to three coordinate axes. The image below illustrates coordinates in 3D space:

![Three-dimensional coordinate axes showing a point and its x, y, and z coordinates.](image-4.png)

An embedding with hundreds of dimensions cannot be drawn directly in ordinary 3D space, but the same idea applies mathematically: the vector is a point in a space with one axis per dimension.

A **vector space** is the mathematical space whose points are vectors. In embedding search, each text vector is a point in a high-dimensional space. A comparison method measures how close or aligned two vectors are in that space.

The axes in an embedding space are learned numerical dimensions. They do not generally correspond to clear human concepts such as "password," "food," or "technology." Similarity is determined by the model's learned representation and the comparison method, not by inspecting one coordinate in isolation.

For example, an embedding model might produce illustrative vectors like these:

| Text | Simplified vector |
|---|---|
| "How do I reset my password?" | `[0.80, 0.20, 0.10]` |
| "I forgot my login password." | `[0.75, 0.25, 0.12]` |
| "How do I cook pasta?" | `[0.10, 0.90, 0.70]` |

The first two sentences have related meanings and may be close under an appropriate metric. The pasta question is about a different topic and may be farther away. These tiny vectors are only for illustration, not actual model outputs.

## 5. Measuring vector similarity

After text has been represented as vectors, a retrieval system needs a way to compare the query vector with document vectors. Common measures include cosine similarity, dot product, and Euclidean distance.

### Cosine similarity

Cosine similarity compares the angle between two vectors:

```text
cosine_similarity(a, b) = (a · b) / (||a|| * ||b||)
```

Here, `a · b` is the dot product, and `||a||` is the length (magnitude) of vector `a`. In many common settings, a higher cosine similarity means the vectors point in more similar directions. The exact score range and interpretation depend on the embedding model and implementation.

### Dot product

The dot product combines vector direction and magnitude. If vectors are normalized to unit length, their dot product equals their cosine similarity. Without normalization, vector magnitude can affect the score as well as direction.

### Euclidean distance

Euclidean distance measures the straight-line distance between two vectors. A smaller distance means the points are closer under this metric.

The right metric and any normalization depend on the embedding model and vector index. A score is a ranking signal, not a probability that a passage is correct or relevant. Retrieval quality should be evaluated on representative questions and documents.

## 6. From embeddings to retrieval in RAG

This diagram shows a simplified embedding and ranking pipeline: four input sentences are converted into 384-dimensional vectors by an embedding model, then compared with a query vector and ranked by similarity.

![Embedding and similarity pipeline: input sentences become vectors, cosine similarity compares them with a query, and candidates are ranked.](image-5.png)

Now consider a knowledge base containing 10,000 document chunks. A typical vector-search flow is:

1. During indexing, convert each document chunk into an embedding and store the vector alongside its text and metadata.
2. When a user asks a question, convert the question into a compatible query embedding.
3. Compare the query vector with the stored document vectors.
4. Rank candidate chunks using the configured similarity or distance measure.
5. Retrieve a selected number of chunks, often called **top-k**.
6. Send the question and retrieved text to the LLM as context.
7. Let the LLM generate an answer from the supplied context.

For example, for "How can I recover my account?", retrieval may find passages about password resets or account recovery even if they do not use exactly the same wording.

The distinction is important:

- **Retrieval** finds and ranks potentially relevant content.
- **Generation** is the LLM's work of composing an answer using the question and retrieved context.

Similarity search does not guarantee that the retrieved passages are correct, complete, or sufficient. The application should evaluate retrieval quality and should not present a similarity score as proof.

## Key takeaways

1. **Tokens** are the units a model processes; token counts affect chunking, context limits, and cost or performance.
2. **Embeddings** represent text as vectors that can be compared for retrieval.
3. **Token embeddings** represent individual tokens inside a model; **text embeddings** commonly represent a whole input with one vector.
4. **Dimensions** count a vector's values. Query and document vectors must be compatible to compare them.
5. **Vector spaces and similarity measures** help rank passages, but their scores are not probabilities or guarantees of correctness.
6. In RAG, retrieval supplies candidate context; the LLM uses that context to generate the response.
