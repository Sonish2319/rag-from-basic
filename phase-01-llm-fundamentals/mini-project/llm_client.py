
import requests


class LLMClient:

    def __init__(self, model="qwen3:4b"):
        self.model = model
        self.api_url = "http://localhost:11434/api/chat"

    def generate(
        self,
        messages,
        temperature=0.3,
        top_p=0.9,
        top_k=40
    ):

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "num_predict": 300
            }
        }

        response = requests.post(
            self.api_url,
            json=payload,
            timeout=300
        )

        response.raise_for_status()

        result = response.json()

        print(f"Debug: Received response from Ollama: {result}")

        answer = result["message"]["content"]

        if not answer:
            raise RuntimeError(
                f"Empty response from Ollama: {result}"
            )

        return {
            "answer": answer,
            "input_tokens": result.get("prompt_eval_count"),
            "output_tokens": result.get("eval_count"),
            "total_duration": result.get("total_duration"),
            "load_duration": result.get("load_duration"),
            "generation_duration": result.get("eval_duration")
        }
