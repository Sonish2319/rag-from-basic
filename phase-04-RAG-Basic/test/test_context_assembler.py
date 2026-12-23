
from src.embedding_engine import EmbeddingEngine
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.context_assembler import ContextAssembler


def main():

    # ----------------------------------
    # 1. Initialize embedding engine
    # ----------------------------------

    print("\nInitializing embedding engine...")

    embedding_engine = EmbeddingEngine()

    # ----------------------------------
    # 2. Load vector store
    # ----------------------------------

    print("\nLoading vector store...")

    vector_store = VectorStore(
        dimension=embedding_engine.dimension,
        model_name=embedding_engine.model_name
    )

    vector_store.load()

    if vector_store.count() == 0:
        print("Vector store is empty. Run main.py first.")
        return

    # ----------------------------------
    # 3. Initialize retriever
    # ----------------------------------

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vectore_store=vector_store
    )

    # ----------------------------------
    # 4. Initialize context assembler
    # ----------------------------------

    context_assembler = ContextAssembler(
        max_context_chars=4000
    )

    # ----------------------------------
    # 5. Get user question
    # ----------------------------------

    question = input("\nAsk a question: ")

    # ----------------------------------
    # 6. Retrieve relevant chunks
    # ----------------------------------

    print("\nRetrieving relevant chunks...")

    retrieved_chunks = retriever.retrieve(
        query=question,
        top_k=5
    )

    if not retrieved_chunks:
        print("No chunks were retrieved.")
        return

    print(
        f"Chunks retrieved: {len(retrieved_chunks)}"
    )

    # ----------------------------------
    # 7. Assemble context
    # ----------------------------------

    print("\nAssembling context...")

    context = context_assembler.assemble_context(
        retrieved_chunks
    )

    # ----------------------------------
    # 8. Build prompt
    # ----------------------------------

    prompt = context_assembler.build_prompt(
        context=context,
        question=question
    )

    # ----------------------------------
    # 9. Display results
    # ----------------------------------

    print("\n========== ASSEMBLED CONTEXT ==========")

    if context:
        print(context)
    else:
        print("No context could be assembled.")

    print("\nContext characters:", len(context))

    print("\n========== FINAL PROMPT ==========")

    print(prompt)

    print("\n========== CONTEXT ASSEMBLY COMPLETE ==========")


if __name__ == "__main__":
    main()
