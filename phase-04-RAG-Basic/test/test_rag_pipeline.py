
from src.rag_pipeline import RAGPipeline


def main():

    # ----------------------------------
    # 1. Initialize complete RAG pipeline
    # ----------------------------------

    rag_pipeline = RAGPipeline(
        embedding_model="all-MiniLM-L6-v2",
        llm_model="qwen3:4b",
        temperature=0.1,
        top_k=5,
        max_context_chars=4000
    )

    # ----------------------------------
    # 2. Start interactive question loop
    # ----------------------------------

    print("\n========== RAG CHAT ==========")

    print("Ask questions about your documents.")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nExiting RAG Chat.")
            break

        if not question:
            print("Please enter a question.")
            continue

        # ----------------------------------
        # 3. Execute RAG pipeline
        # ----------------------------------

        try:

            answer = rag_pipeline.ask(question)

            print("\nAssistant:")
            print(answer)

        except Exception as error:

            print("\nAn error occurred:")
            print(error)


if __name__ == "__main__":
    main()
