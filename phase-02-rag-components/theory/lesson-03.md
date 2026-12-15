# How Ollama Works with a Python Application

> **Big idea:** A Python application sends requests to Ollama, Ollama runs the selected model, and the response is returned to Python.

This lesson follows a request from a Python script to your existing `qwen3:4b` model and back.

## 1. The three parts

Ollama and your Python application are separate programs:

| Part | Responsibility |
|---|---|
| **Python application** | Sends a prompt and uses the response in your program. |
| **Ollama server** | Accepts requests, manages models, runs inference, and returns responses. |
| **Qwen3:4b model** | Processes the input and generates text. |

![Diagram showing a Python application communicating with the Ollama server, which runs the Qwen3:4b model.](image-2.png)

Python does not directly execute the model. It communicates with Ollama, which handles model execution.

## 2. What happens when you run a Python file?

Before making a request, Ollama must be installed and running, and the requested model must be available locally. For example:

```powershell
ollama pull qwen3:4b
```

Then run your Python application:

```powershell
python token_experiment.py
```

The request lifecycle is:

1. **Python executes your code** and imports the Ollama Python library.
2. **Your code calls `ollama.chat()`** with a model name and messages.
3. **The client sends a request** to Ollama's local HTTP API.
4. **Ollama selects and runs the model.** If needed, it loads the model into memory.
5. **Ollama returns the response** to the Python client.
6. **Your application reads the result**, such as the assistant's message.

For example:

```python
import ollama

response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "Explain tokenization.",
        }
    ],
    stream=False,
)

print(response.message.content)
```

The Python library is a **client** for Ollama. It makes the HTTP request and gives your code a convenient Python response object; it is not the model or the server.

## 3. What does Ollama do?

Ollama acts as a local model runtime and API server. It can:

- Download and manage model files.
- Load a model into available memory.
- Accept requests through its API.
- Run inference, which is the process of generating a response.
- Return generated text and request metadata.

These commands have different roles:

```powershell
ollama pull qwen3:4b
```

Downloads the model so it is available locally.

```powershell
ollama run qwen3:4b
```

Starts an interactive conversation with the model from the command line.

```python
ollama.chat(...)
```

Sends a chat request from a Python application to the Ollama server.

The Python library, Ollama server, and Qwen model are three distinct components.

## 4. The HTTP request and response

The Python client sends a request to Ollama's local API. The default API address is `http://localhost:11434`; the chat endpoint is `/api/chat`.

The earlier Python example is conceptually similar to this HTTP request:

```http
POST /api/chat HTTP/1.1
Host: localhost:11434
Content-Type: application/json
```

The request body is JSON:

```json
{
  "model": "qwen3:4b",
  "messages": [
    {
      "role": "user",
      "content": "Hello Ollama!"
    }
  ],
  "stream": false
}
```

Ollama processes the request and returns a JSON response. A simplified example is:

```json
{
  "model": "qwen3:4b",
  "message": {
    "role": "assistant",
    "content": "Hello! How can I help you?"
  },
  "done": true
}
```

Actual responses can include additional fields, such as timing and token-count metadata.

Key terms:

- **`localhost`** means the request is sent to a service on your own computer.
- **`11434`** is Ollama's default API port.
- **`POST`** is an HTTP method used to send data to a server.
- **JSON** is the format used for the request and response data.
- **`/api/chat`** is the Ollama API endpoint for chat requests.

![Diagram illustrating the request, inference, and response flow inside Ollama.](image-3.png)

## 5. Streaming and non-streaming responses

With non-streaming behavior, the application receives the complete response after generation finishes:

```python
response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "Explain AI.",
        }
    ],
    stream=False,
)

print(response.message.content)
```

With streaming enabled, the client can process response chunks as they arrive:

```python
import ollama

stream = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "Explain AI.",
        }
    ],
    stream=True,
)

for chunk in stream:
    print(chunk.message.content, end="", flush=True)
```

Each chunk may contain part of the response; a chunk is not necessarily one complete word or one model token.

| Non-streaming | Streaming |
|---|---|
| Waits for generation to finish. | Delivers response chunks while generation continues. |
| Convenient when the complete answer is needed at once. | Useful for showing a response progressively, such as in a chat interface. |

Streaming can make an application feel more responsive, though the model still needs time to generate the full answer.

## Key takeaways

1. The **Python application** sends requests; the **Ollama server** handles them; the **model** generates the text.
2. The Ollama Python library is a client for the server, not the model itself.
3. Ollama's chat API accepts a model name and message list at `/api/chat`.
4. A non-streaming request returns the completed response; a streaming request yields response chunks as they arrive.
