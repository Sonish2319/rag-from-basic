
class ContextAssembler:

    def __init__(self, max_context_chars=4000):

        if max_context_chars <= 0:
            raise ValueError(
                "max_context_chars must be greater than zero"
            )

        self.max_context_chars = max_context_chars

    def assemble_context(self, retrieved_chunks):
        """
        Select, deduplicate, order and format retrieved chunks.

        The context size is limited by max_context_chars.
        """

        if not retrieved_chunks:
            return ""

        # ----------------------------------
        # 1. Order chunks by similarity
        # ----------------------------------

        sorted_chunks = sorted(
            retrieved_chunks,
            key=lambda chunk: chunk["similarity"],
            reverse=True
        )

        selected_chunks = []
        seen_content = set()

        current_length = 0

        # ----------------------------------
        # 2. Process retrieved chunks
        # ----------------------------------

        for chunk in sorted_chunks:

            content = chunk["content"].strip()

            if not content:
                continue

            # Normalize content for duplicate checking
            normalized_content = " ".join(
                content.lower().split()
            )

            if normalized_content in seen_content:
                continue

            metadata = chunk.get("metadata", {})

            source = metadata.get(
                "source",
                "Unknown source"
            )

            chunk_id = chunk.get(
                "id",
                "Unknown chunk"
            )

            # ----------------------------------
            # 3. Format individual chunk
            # ----------------------------------

            formatted_chunk = (
                f"[Source: {source} | Chunk: {chunk_id}]\n"
                f"{content}"
            )

            # Account for separator between chunks
            separator_length = 2 if selected_chunks else 0

            required_length = (
                len(formatted_chunk) + separator_length
            )

            # ----------------------------------
            # 4. Enforce context size limit
            # ----------------------------------

            if current_length + required_length > self.max_context_chars:
                continue

            selected_chunks.append(formatted_chunk)

            seen_content.add(normalized_content)

            current_length += required_length

        # ----------------------------------
        # 5. Combine selected chunks
        # ----------------------------------

        context = "\n\n".join(selected_chunks)

        return context

    def build_prompt(self, context, question):
        """
        Build a prompt containing retrieved context
        and the user's question.
        """

        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        if not context:
            context = "No relevant context was retrieved."

        prompt = f"""
You are a helpful AI assistant.

Answer the user's question using the provided context.

Instructions:
1. Use the provided context as your primary source.
2. Do not invent facts that are not supported by the context.
3. If the context does not contain enough information,
   clearly state that you do not have enough information.
4. Give a clear and concise answer.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

        return prompt.strip()
