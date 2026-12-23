
from src.embedding_engine import EmbeddingEngine
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.context_assembler import ContextAssembler
from src.llm_engine import LLMEngine


class RAGPipeline:

    def __init__(
        self,
        embedding_model="all-MiniLM-L6-v2",
        llm_model="qwen3:4b",
        temperature=0.1,
        top_k=5,
        max_context_chars=4000,
        storage_path="data/vector_store.json"
    ):

        print("\nInitializing RAG Pipeline...")

        # ----------------------------------
        # 1. Initialize embedding engine
        # ----------------------------------

        self.embedding_engine = EmbeddingEngine(
            model_name=embedding_model
        )

        # ----------------------------------
        # 2. Initialize vector store
        # ----------------------------------

        self.vector_store = VectorStore(
            dimension=self.embedding_engine.dimension,
            model_name=self.embedding_engine.model_name,
            storage_path=storage_path
        )

        self.vector_store.load()

        if self.vector_store.count() == 0:
            raise ValueError(
                "Vector store is empty. Run main.py first."
            )

        # ----------------------------------
        # 3. Initialize retriever
        # ----------------------------------

        self.retriever = Retriever(
            embedding_engine=self.embedding_engine,
            vectore_store=self.vector_store
        )

        # ----------------------------------
        # 4. Initialize context assembler
        # ----------------------------------

        self.context_assembler = ContextAssembler(
            max_context_chars=max_context_chars
        )

        # ----------------------------------
        # 5. Initialize LLM engine
        # ----------------------------------

        self.llm_engine = LLMEngine(
            model_name=llm_model,
            temperature=temperature
        )

        # ----------------------------------
        # 6. Store pipeline configuration
        # ----------------------------------

        self.top_k = top_k

        print("\nRAG Pipeline initialized successfully!")

    def ask(self, question, threshold=None):
        """
        Execute the complete RAG pipeline.

        Flow:
        Question -> Retrieval -> Context Assembly
        -> Prompt Construction -> LLM Generation
        """

        # ----------------------------------
        # 1. Validate question
        # ----------------------------------

        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        print("\nRetrieving relevant information...")

        # ----------------------------------
        # 2. Retrieve relevant chunks
        # ----------------------------------

        retrieved_chunks = self.retriever.retrieve(
            query=question,
            top_k=self.top_k,
        )

        if not retrieved_chunks:
            return (
                "I could not find relevant information "
                "in the available documents."
            )

        print(
            f"Retrieved {len(retrieved_chunks)} chunks."
        )

        # ----------------------------------
        # 3. Assemble context
        # ----------------------------------

        print("Assembling context...")

        context = self.context_assembler.assemble_context(
            retrieved_chunks
        )

        if not context:
            return (
                "I could not assemble relevant context "
                "from the retrieved documents."
            )

        # ----------------------------------
        # 4. Build prompt
        # ----------------------------------

        prompt = self.context_assembler.build_prompt(
            context=context,
            question=question
        )

        # ----------------------------------
        # 5. Generate answer
        # ----------------------------------

        print("Generating answer using LLM...")

        answer = self.llm_engine.generate(prompt)

        return answer
