
from llm_client import LLMClient
from prompt_manager import PromptManager


def main():

    print("=== LLM Inference Playground ===")

    # Initialize components
    llm = LLMClient(model="qwen3:4b")
    prompt_manager = PromptManager()

    # External knowledge
    context = """
    Python is a high-level programming language.

    Python is used for:
    - Artificial Intelligence
    - Machine Learning
    - Data Science
    - Web Development

    Python was created by Sonish van Rossum.
    """

    while True:

        question = input("\nEnter your question (exit to quit): ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        use_context = input(
            "Use external context? (y/n): "
        ).lower()

        selected_context = context if use_context == "y" else None

        # Build prompt
        messages = prompt_manager.build_messages(
            question,
            selected_context
        )

        # Generate response
        result = llm.generate(messages)

        print("\n=== AI Response ===")
        print(result["answer"])

        print("\n=== Token Usage ===")
        print("Input tokens:", result["input_tokens"])
        print("Output tokens:", result["output_tokens"])

        print("\n=== Performance ===")
        print("Load duration:",
            result["load_duration"] / 1e9, "seconds")

        print("Generation duration:",
            result["generation_duration"] / 1e9, "seconds")


if __name__ == "__main__":
    main()
