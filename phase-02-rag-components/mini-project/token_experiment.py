
# import ollama

# response = ollama.chat(
#     model="qwen3:4b",
#     messages=[
#         {
#             "role": "user",
#             "content": "Explain tokenization in simple terms."
#         }
#     ]
# )

# print("================= Raw Response ======================:")

# print(response)

# print("================= End Raw Response ======================:")

# print("=======================================:")

# print(response.message.content)

# print("\nToken Statistics:")
# print("Prompt tokens:", response.prompt_eval_count)
# print("Generated tokens:", response.eval_count)


import ollama

stream = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "Explain AI."
        }
    ],
    stream=True
)

for chunk in stream:
    print(chunk.message.content, end="", flush=True)