# RAG vs. Fine-Tuning vs. Long Context

> **Big idea:** RAG supplies selected external information at answer time, fine-tuning adapts model behavior through training, and a long context window lets a model process more input in one request. These approaches solve different problems and can be combined.

## Learning goals

After this lesson, you should be able to:

- Explain how RAG, fine-tuning, and long-context prompting differ.
- Choose an approach based on the information and behavior an application needs.
- Describe what LoRA, QLoRA, and quantization do.

## 1. The problem: giving an LLM additional information

Imagine you are building an assistant for a software company. It should work with:

- Internal technical documentation
- Coding standards
- Thousands of project files
- A preferred response format
- Frequently updated company policies

There are several ways to provide information or adapt the assistant. The right choice depends on whether you need current facts, specialized behavior, or the ability to process a large input at once.

## 2. Retrieval-Augmented Generation (RAG)

RAG retrieves relevant information from an external source and supplies it to the LLM when a question is asked. The model's learned parameters do not need to change.

Suppose the knowledge base contains:

```text
database_architecture.md

Our application uses MySQL 8.0.
The database contains three main schemas:
- users
- transactions
- notifications

The notification service uses Redis for temporary message storage.
```

An employee asks, “What database does our application use?” A RAG system:

1. Represents the question for search (often with an embedding).
2. Finds relevant passages in the knowledge base.
3. Adds those passages to the question sent to the LLM.
4. Generates an answer from the supplied context.

The LLM receives input similar to:

```text
System:
You are a technical assistant. Answer from the supplied context.

Context:
Our application uses MySQL 8.0.

Question:
What database does our application use?
```

The answer can be: “The application uses MySQL 8.0.”

```text
External knowledge source
          |
          v
Retrieve relevant passages
          |
          v
Question + passages -> LLM -> Answer
```

### When RAG is a good fit

Use RAG when an application needs to work with:

- Frequently changing information
- Private or organization-specific documents
- Large collections where only a few passages are relevant per question
- Answers that should link back to source documents

**Advantages**

- Update the knowledge source without retraining the LLM.
- Retrieve only selected passages rather than sending an entire collection.
- Preserve source metadata to support citations and traceability.
- Connect different knowledge sources to the same application.

**Trade-offs**

- Retrieval quality affects answer quality; relevant evidence can be missed.
- Documents must be processed, indexed, updated, and sometimes deleted.
- Retrieval adds latency and system components.
- Irrelevant or conflicting passages can mislead the model.

RAG can make current information available to a model, but it does not guarantee that the model will use that information correctly.

## 3. Fine-tuning

Fine-tuning continues training a pretrained model on examples for a target task or behavior. Training changes some or all of the model's parameters.

For example, a company may want technical answers to follow a consistent structure:

```text
Problem:
Explanation:
Root Cause:
Solution:
Code Example:
```

A fine-tuning dataset could contain many examples of questions paired with answers in that format. The model is trained to produce outputs that better match those examples.

### How fine-tuning works

```text
Pretrained model + specialized examples
                  |
                  v
      Training and parameter updates
                  |
                  v
       Model adapted for a task
```

In a typical supervised fine-tuning process:

1. Feed training examples to the model.
2. Compare its predictions with the expected outputs.
3. Calculate a loss that measures the difference.
4. Use gradients and an optimizer to update trainable parameters.
5. Repeat across the training examples.

### Is fine-tuning a document database?

No. Training examples can teach patterns and may influence what facts a model recalls, but fine-tuning is not a reliable substitute for searchable, versioned source documents.

- Changing a policy may require another training run or a separate update mechanism.
- The model may not recall an exact detail consistently.
- Source attribution is not inherent to fine-tuning.
- Training on old information can reinforce outdated answers.

For frequently changing facts, RAG is generally a better way to supply the current source material. Fine-tuning is more appropriate when the model needs to learn a recurring task, tone, format, or domain-specific response pattern.

## 4. Long context windows

A context window is the amount of text, measured in tokens, that a model can process in one request. Depending on the model and API, it includes input such as instructions, conversation history, questions, and documents, as well as room for generated output.

With a model that supports a sufficiently large context window, an application could include a collection of documents directly in its prompt:

```text
System:
You are a technical assistant.

Context:
[Technical documentation]

Question:
How does our notification service work?
```

The model processes the supplied material and generates an answer. This approach does not require a separate retrieval step, but all included input and generated output must fit within the model's limits.

```text
Selected documents + question
              |
              v
       LLM context window
              |
              v
          Answer
```

**Advantages**

- A simple design for a small number of documents.
- No separate retrieval index is required.
- The model can consider relationships across the material included in the same request.

**Trade-offs**

- Larger inputs generally increase processing cost and latency.
- Input and output must fit within the context limit.
- Re-sending unchanged documents for repeated questions can be wasteful.
- Relevant details can be overlooked when buried in very long inputs, sometimes called the “Lost in the Middle” problem.
- Supplying an entire large collection for every question is often inefficient.

A larger context window increases how much input can be processed; it does not guarantee that every detail will be noticed or used correctly.

## 5. Compare the approaches

| Question | RAG | Fine-tuning | Long context |
|---|---|---|---|
| **Main purpose** | Provide external information at answer time | Adapt task behavior or response patterns | Process more input in one request |
| **Changes model parameters?** | No | Yes, for the parameters being fine-tuned | No |
| **Uses an external source at answer time?** | Yes | Not inherently | Only if the application includes it in the prompt |
| **How is knowledge updated?** | Update or re-index the source | Usually requires further training or another update path | Include the updated content in the request |
| **Can support citations?** | Yes, when source metadata is retained and checked | Not inherently | Yes, when source details are included and checked |
| **Good fit for large collections?** | Often, with effective retrieval | Not as a document lookup mechanism | Can become costly or impractical |
| **Typical trade-off** | Retrieval quality and infrastructure | Training data, compute, and model maintenance | Input cost, latency, and context limits |

### A practical decision guide

| Need | Consider |
|---|---|
| Information changes frequently | RAG |
| Access to private documents | RAG with appropriate access controls |
| A specialized task or consistent response pattern | Prompting first; fine-tuning if examples and evaluation justify it |
| Analysis of a few long documents together | Long context |
| Answers linked to source documents | RAG or source-aware long-context processing |
| Current knowledge and specialized behavior | RAG combined with fine-tuning |

These are not mutually exclusive choices. For example, a fine-tuned model can still use RAG to answer questions from current company documents.

## 6. LoRA and QLoRA

Full fine-tuning updates many or all of a pretrained model's parameters. For a large model, training and storing those updates can require substantial memory and compute.

### LoRA: Low-Rank Adaptation

LoRA freezes the pretrained model's original weights and adds smaller trainable adapter weights to selected layers. Training updates the adapters rather than all of the original weights.

```text
Frozen pretrained weights + trainable LoRA adapters
                         |
                         v
             Adapted model behavior
```

This can reduce the number of trainable parameters and the storage required for a task-specific adaptation. It does not mean that the base model takes no memory: the base weights still need to be available during training and use.

### QLoRA: Quantized Low-Rank Adaptation

QLoRA combines LoRA adapters with a quantized, frozen base model. Quantization stores the base weights at lower precision, which can reduce the memory needed to load them during training. The adapter weights remain trainable.

```text
LoRA:  frozen base model + trainable adapters
QLoRA: quantized, frozen base model + trainable adapters
```

QLoRA commonly uses 4-bit NormalFloat (NF4) quantization. The original QLoRA approach also introduced techniques such as double quantization and paged optimizers to reduce memory use. Exact configurations vary by implementation.

### What is quantization?

Quantization represents model values with fewer bits than a higher-precision representation. For example, 4-bit weights use fewer bits per stored value than 16-bit weights, so the weight storage can be much smaller.

Lower precision is an approximation, so it can affect model quality or numerical behavior. Quantization methods are designed to manage that trade-off. In QLoRA, the base model is quantized for memory efficiency while LoRA adapters are trained to adapt its behavior.

## Key takeaways

1. **RAG** retrieves external information and supplies it to the model at answer time.
2. **Fine-tuning** changes model parameters to adapt behavior; it is not a dependable replacement for a searchable source of current facts.
3. **Long context** allows more input in one request, but does not guarantee that every detail will be used.
4. RAG, fine-tuning, and long context solve different problems and can be combined.
5. **LoRA** trains small adapters while keeping base weights frozen; **QLoRA** also quantizes the frozen base model.
6. **Quantization** reduces the number of bits used to represent values, trading some precision for lower memory use.
