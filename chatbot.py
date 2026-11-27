import requests

conversation = []

print("Offline AI Chatbot Started!")
print("Type 'exit' to stop.\n")

while True:
    question = input("You: ")

    if question.lower() == "exit":
        break

    conversation.append({
        "role": "user",
        "content": question
    })

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:1.5b",
            "messages": conversation,
            "stream": False
        }
    )

    answer = response.json()["message"]["content"]

    print("AI:", answer)

    conversation.append({
        "role": "assistant",
        "content": answer
    })