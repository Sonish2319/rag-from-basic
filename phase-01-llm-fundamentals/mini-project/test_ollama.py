
import requests
import json

url = "http://localhost:11434/api/chat"

payload = {
    "model": "qwen3:4b",
    "messages": [
        {
            "role": "user",
            "content": "Who created Python?"
        }
    ],
    "stream": False
}

print("Sending request to Ollama...")

response = requests.post(
    url,
    json=payload,
    timeout=300
)

print("\nHTTP Status:", response.status_code)

print("\nRaw HTTP Response:")
print(response.text)

print("\nParsed Response:")
print(json.dumps(response.json(), indent=4))
