import requests
import json

url = "http://127.0.0.1:11434/api/chat"

payload = {
    "model": "llama3:8b",
    "messages": [
        {"role": "user", "content": "Say hello in one sentence"}
    ]
}

response = requests.post(url, json=payload, stream=True)

full_answer = ""

for line in response.iter_lines():
    if line:
        data = json.loads(line.decode("utf-8"))
        if "message" in data:
            full_answer += data["message"]["content"]

print("Final Answer:")
print(full_answer)
