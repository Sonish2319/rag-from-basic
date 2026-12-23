
import ollama


class LLMEngine:

    def __init__(
        self,
        model_name="qwen3:4b",
        temperature=0.1
    ):

        self.model_name = model_name
        self.temperature = temperature

        print(
            f"LLM Engine initialized with: {self.model_name}"
        )

    def generate(self, prompt):
        """
        Send a prompt to Ollama and return
        the generated response.
        """

        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        # ----------------------------------
        # 1. Send prompt to Ollama
        # ----------------------------------

        response = ollama.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": self.temperature
            }
        )

        # ----------------------------------
        # 2. Extract generated answer
        # ----------------------------------

        answer = response.message.content

        return answer.strip()
