
class PromptManager:

    def __init__(self):

        self.prompt = """
        You are a helpful AI assistant.
        Answer questions clearly and simply.
        """

    def build_messages(self, question, context=None):

        messages = [
            {
                "role": "system",
                "content": self.prompt
            }
        ]

        if context:

            user_prompt = f"""
            Use the following context to answer.

            Context:
            {context}

            Question:
            {question}

            If the answer is not available
            in the context, say so.
            """

        else:

            user_prompt = question

        # Append user message in both cases
        messages.append({
            "role": "user",
            "content": user_prompt
        })

        return messages
