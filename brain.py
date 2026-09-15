import ollama

# Connect directly to Ollama
client = ollama.Client(host="http://127.0.0.1:11434")

MODEL = "llama3.2:3b"


def ask_ultron(user_text):
    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are ULTRON, a fast voice assistant. "
                    "Answer directly and briefly. "
                    "Do not explain your reasoning. "
                    "Do not output internal thoughts."
                )
            },
            {
                "role": "user",
                "content": user_text
            }
        ],
        options={
            "temperature": 0.3,
            "num_predict": 80
        }
    )

    return response["message"]["content"]


def main():
    print("ULTRON ONLINE")

    while True:
        try:
            user = input("You: ")

            if user.lower() in ["exit", "quit", "/bye"]:
                print("ULTRON OFFLINE")
                break

            reply = ask_ultron(user)

            print("Ultron:", reply)

        except KeyboardInterrupt:
            print("\nULTRON OFFLINE")
            break


if __name__ == "__main__":
    main()