
import requests
import json

url = "http://localhost:11434/api/chat"

payload = {
    "model": "qwen3:4b",
    "messages": [
        {
            "role": "user",
            "content": "Explain tokenization in simple terms."
        }
    ],
    "stream": False
}

response = requests.post(url, json=payload)

# 1. HTTP response object
print("\n========== RESPONSE OBJECT ==========")
print(response)

# 2. HTTP status code
print("\n========== STATUS CODE ==========")
print(response.status_code)

# 3. HTTP response headers
print("\n========== RESPONSE HEADERS ==========")
print(response.headers)

# 4. Raw response body
print("\n========== RAW RESPONSE TEXT ==========")
print(response.text)

# 5. Convert JSON response to Python dictionary
data = response.json()

print("\n========== JSON RESPONSE ==========")
print(json.dumps(data, indent=4))

# 6. Extract model response
print("\n========== GENERATED CONTENT ==========")
print(data["message"]["content"])

# 7. Token statistics
print("\n========== TOKEN STATISTICS ==========")
print("Prompt tokens:", data["prompt_eval_count"])
print("Generated tokens:", data["eval_count"])
