# Large Language Models: From Prompt to Response

> **In one sentence:** An LLM turns text into tokens, processes those tokens in context, and generates a response by repeatedly selecting a likely next token.

This guide introduces the core ideas behind large language models (LLMs), how inference works, why models have limitations, and how supplying external context can make answers more useful.

## What you will learn

- The difference between **training** and **inference**
- How text becomes tokens and numerical representations
- What happens inside a transformer at a high level
- How a model generates a response one token at a time
- What context windows and generation settings mean
- How retrieval-augmented generation (RAG) differs from fine-tuning

## 1. Training and inference

| | Training | Inference |
|---|---|---|
| **Purpose** | Learn patterns from training data | Produce an output from an input |
| **What changes** | Model parameters are adjusted | Parameters are generally fixed |
| **When it happens** | During model development or fine-tuning | Whenever someone uses the model |
| **Analogy** | Studying and practicing | Answering a question using what was learned |

During training, a model learns statistical patterns in data by adjusting its parameters. During inference, it uses those learned parameters and the current input to generate an output. A normal inference request does **not** permanently teach the model new facts.

## 2. The response-generation pipeline

Here is a simplified view of what happens when you ask, “What is the capital of Nepal?”

```text
Your prompt
    |
    v
Tokenizer: text -> token IDs
    |
    v
Embedding + position information
    |
    v
Transformer layers: attention + neural-network computations
    |
    v
Scores for possible next tokens
    |
    v
Select a token -> append it to the sequence -> repeat
    |
    v
Final response: "The capital of Nepal is Kathmandu."
```

The diagram is simplified: real models have many layers and implementation details. The key idea is that generation is iterative. The model predicts a next token, adds it to the input sequence, then predicts again until it reaches a stopping condition, such as an end-of-turn token or a length limit.

## 3. From text to numbers

### Tokenization

A **token** is a unit chosen by a model's tokenizer. It may be a whole word, part of a word, punctuation, or another text unit. Tokens are not always the same as words.

For example, a tokenizer might split:

```text
"Python is powerful."
```

into:

```text
["Python", " is", " powerful", "."]
```

The exact split depends on the tokenizer. Each token is mapped to an integer ID:

| Token | Example token ID |
|---|---:|
| `Python` | `15234` |
| ` is` | `374` |
| ` powerful` | `8942` |
| `.` | `13` |

Those numbers are **identifiers**, not measurements. Token ID `200` is not inherently more meaningful than token ID `100`.

### Embeddings

The model looks up a learned **embedding vector** for each token ID. A vector is a list of numbers the neural network can process.

```text
Token ID -> embedding vector
15234    -> [0.21, -0.45, 0.82, 0.16, ...]
```

Real embeddings usually have many dimensions. The values are learned during training; they are not hand-written definitions of a word.

### Position information

The model also needs information about token order. Position information helps it distinguish sequences such as “dog bites person” from “person bites dog.” How this information is represented varies across model architectures.

## 4. How transformer layers use context

A **transformer** processes token representations through repeated layers. At a high level, each layer combines information from the sequence and transforms it into richer representations.

### Self-attention

Self-attention lets a token's representation take other tokens in the available context into account. For example, in “The animal didn't cross the road because **it** was tired,” attention can help connect “it” with relevant earlier context.

Attention uses three learned projections, commonly called **query (Q)**, **key (K)**, and **value (V)**. A useful intuition is:

- **Query:** what information this position is looking for
- **Key:** what information each position can offer
- **Value:** the information that can be combined

These are not literal questions or labels understood by the model; they are mathematical representations used in attention calculations. **Multi-head attention** runs several attention patterns in parallel. Other transformer components, including feed-forward networks, further transform the representations.

### From representations to token scores

At the end of a generation step, the model produces a score for each possible next token. These scores are called **logits**. A selection or sampling procedure uses them to choose the next token.

## 5. Choosing the next token

The model does not usually select from its scores in a single fixed way. Generation settings influence which tokens can be considered and how likely alternatives are chosen.

### Temperature

**Temperature** adjusts how concentrated or spread out the token choices are:

- **Lower temperature:** tends to favor the highest-scoring choices and produce more predictable text.
- **Higher temperature:** tends to make less likely alternatives more competitive and produce more varied text.

Temperature changes the selection behavior; it does not add knowledge or guarantee correctness. The exact effect depends on the model and serving system.

### Top-p and top-k

- **Top-p (nucleus sampling):** considers a set of likely tokens whose cumulative probability reaches a chosen threshold.
- **Top-k:** limits consideration to the `k` highest-scoring tokens.

These controls are often combined with temperature. Their exact interaction and defaults depend on the model API. For example, the mini-project's client supplies `temperature=0.3`, `top_p=0.9`, and `top_k=40`.

## 6. Context window and token limits

A model's **context window** is the maximum amount of input and generated content it can handle in one model invocation. It is measured in tokens, not characters or pages.

The available capacity may need to fit several things:

```text
system instructions + conversation history + supplied documents + new question + generated response
```

If the combined content exceeds the model's limit, an application may need to shorten the history, select fewer documents, or otherwise manage the input. The limit differs between models and can also depend on how a service configures them.

## 7. What LLMs can get wrong

| Limitation | What it means | Practical response |
|---|---|---|
| **Knowledge gaps** | The model may not have learned a relevant fact or may not have access to your organization's documents. | Supply trustworthy context or connect an appropriate data source. |
| **Out-of-date knowledge** | Training data does not automatically refresh when the world changes. | Retrieve current information at answer time or use an updated model. |
| **Hallucinations** | The model can generate plausible-sounding claims that are unsupported or false. | Verify important claims; use grounded answers and source checks where possible. |
| **Context limits** | The model cannot process an unlimited amount of text in one request. | Select and prioritize the most relevant information. |
| **Sensitivity to prompts and settings** | Wording and generation settings can affect the output. | Give clear instructions and evaluate outputs on representative examples. |

An LLM generates likely text; it is not automatically a database, a live search engine, or a fact-checker.

## 8. Supplying context and introducing RAG

### Without external context

```text
Question -> LLM uses its learned patterns -> Generated answer
```

### With supplied context

```text
Question + context provided by the application -> LLM -> Context-informed answer
```

Providing context can help, but it does not by itself mean the application uses RAG. In the mini-project, the Python context is defined in the program and optionally added to the prompt. That demonstrates **context-augmented prompting**.

### Retrieval-augmented generation

**RAG** adds a retrieval step that finds relevant material for a user's question and supplies it to the LLM:

```text
Documents -> prepare and index
                       |
User question -> retrieve relevant passages
                       |
Question + retrieved passages -> LLM -> Answer, ideally with source references
```

A typical RAG system prepares documents for search, retrieves relevant passages at query time, and places selected passages into the model's prompt. The model's learned parameters are normally unchanged; the application changes the information provided for that request.

Retrieved context can improve relevance, but it does not guarantee a correct answer. Retrieval quality, document quality, prompt instructions, and the model's response all matter. Applications should handle missing or conflicting evidence and preserve source information when citations are required.

## 9. RAG versus fine-tuning

| | RAG | Fine-tuning |
|---|---|---|
| **Main goal** | Give the model relevant external information at request time | Adjust model behavior by further training it |
| **Changes model parameters?** | Normally no | Yes |
| **Good fit for** | Private, changing, or source-based knowledge | Style, format, or repeated task behavior |
| **Updating information** | Update the searchable data source | Usually requires another training or fine-tuning step |
| **Citations** | Can retain retrieved sources for attribution | Does not inherently provide source citations |

Choose based on the problem. RAG is often a practical way to ground answers in changing documents. Fine-tuning can help with consistent behavior or specialized patterns, but should not be treated as a simple replacement for a frequently updated knowledge store. The two approaches can also be combined.

## 10. What to observe in the mini-project

The `mini-project` provides a small local inference example:

1. A question is collected from the user.
2. The program optionally adds its predefined Python context.
3. The prompt manager builds system and user messages.
4. The client sends them to a local Ollama chat endpoint.
5. The model returns an answer and usage/performance values.

The reported **input tokens** and **output tokens** help describe how much text was processed and generated. They are counts, not measures of answer quality. Load and generation durations help observe performance, which can vary with hardware, model, and request.

This example is intentionally simpler than a full RAG system: it does not search a document collection or select passages dynamically.

## Quick reference

| Term | Meaning |
|---|---|
| **Token** | A tokenizer-defined unit of text |
| **Token ID** | Integer identifier for a token |
| **Embedding** | Learned vector representation of a token |
| **Transformer** | Neural-network architecture used to process token sequences |
| **Self-attention** | Operation that combines information across positions in a sequence |
| **Logits** | Scores for possible next tokens |
| **Inference** | Generating an output from a trained model |
| **Context window** | Maximum input-and-output token capacity for an invocation |
| **RAG** | Retrieving external information and supplying it to a model at answer time |
| **Fine-tuning** | Further training that adjusts model parameters |

## Key takeaways

1. Text is tokenized and converted into numerical representations before model processing.
2. Transformers use context to build representations, and an LLM generates responses one token at a time.
3. A model's answer can be fluent without being correct; verify important information.
4. Supplying context does not change model parameters. RAG is a particular approach that retrieves relevant context dynamically.
5. RAG and fine-tuning solve different problems and may be used together.
