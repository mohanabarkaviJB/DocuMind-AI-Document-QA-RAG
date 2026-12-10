import requests

def create_embedding(text):
    url = "http://localhost:11434/api/embeddings"

    data = {
        "model": "nomic-embed-text",
        "prompt": text
    }

    response = requests.post(url, json=data)

    result = response.json()

    return result["embedding"]