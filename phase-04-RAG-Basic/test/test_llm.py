
from src.embedding_engine import EmbeddingEngine
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.context_assembler import ContextAssembler
from src.llm_engine import LLMEngine


def main():

    print("\n========== BASIC RAG ENGINE ==========")

    # ----------------------------------
    # 1. Initialize embedding engine
    # ----------------------------------

    print("\n[1/5] Initializing embedding engine...")

    embedding_engine = EmbeddingEngine()

    # ----------------------------------
    # 2. Load vector store
    # ----------------------------------

    print("\n[2/5] Loading vector store...")

    vector_store = VectorStore(
        dimension=embedding_engine.dimension,
        model_name=embedding_engine.model_name
    )

    vector_store.load()

    if vector_store.count() == 0:
        print("Vector store is empty. Run main.py first.")
        return

    print("Stored records:", vector_store.count())

    # ----------------------------------
    # 3. Initialize retrieval components
    # ----------------------------------

    print("\n[3/5] Initializing retrieval components...")

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vectore_store=vector_store
    )

    context_assembler = ContextAssembler(
        max_context_chars=4000
    )

    # ----------------------------------
    # 4. Initialize LLM engine
    # ----------------------------------

    print("\n[4/5] Initializing LLM engine...")

    llm_engine = LLMEngine(
        model_name="qwen3:4b",
        temperature=0.1
    )

    # ----------------------------------
    # 5. Get user question
    # ----------------------------------

    question = input("\nAsk a question: ").strip()

    if not question:
        print("Question cannot be empty.")
        return

    # ----------------------------------
    # 6. Retrieve relevant chunks
    # ----------------------------------

    print("\nRetrieving relevant documents...")

    retrieved_chunks = retriever.retrieve(
        query=question,
        top_k=5
    )

    print("Chunks retrieved:", len(retrieved_chunks))

    # ----------------------------------
    # 7. Assemble context
    # ----------------------------------

    print("\nAssembling context...")

    context = context_assembler.assemble_context(
        retrieved_chunks
    )

    print("Context characters:", len(context))

    # ----------------------------------
    # 8. Build prompt
    # ----------------------------------

    prompt = context_assembler.build_prompt(
        context=context,
        question=question
    )

    # ----------------------------------
    # 9. Generate answer
    # ----------------------------------

    print("\nGenerating answer using Qwen...")

    answer = llm_engine.generate(prompt)

    # ----------------------------------
    # 10. Display answer
    # ----------------------------------

    print("\n========== RAG ANSWER ==========")

    print(answer)

    print("\n========== RAG PROCESS COMPLETE ==========")


if __name__ == "__main__":
    main()
