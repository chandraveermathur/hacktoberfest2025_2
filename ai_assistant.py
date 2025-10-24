import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

MODEL_ID = "google/gemma-2-2b-it"

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

messages = [{"role": "system", "content": "Act as an AI Assistant. Keep replies short and clear."}]

print("\nHF Chatbot. Type 'exit' to quit. \n")

while True:
    user_text = input("You: ").strip()
    if user_text.lower() in {"exit", "quit"}:
        print("Bit: Bye")
        break
    
    messages.append({"role": "user", "content": user_text})

    try:
        resp = client.chat_completion(\
            messages=messages, 
            max_tokens=200, 
            temperature=0.7, top_p=0.9,
            stop=["\nUser:", "\nSystem:"]
            )

        bot_text = resp.choices[0].message["content"]

    except Exception as e:
        print(f"Bot (error): {e}")
        messages.pop()
        continue

    print(f"Bot: {bot_text}\n")
    messages.append({"role": "assistant", "content": bot_text})
