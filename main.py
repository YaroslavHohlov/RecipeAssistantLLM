from fastapi import FastAPI
import ollama

app = FastAPI()

@app.post('/chat')
def chat(prompt: str):
    response = ollama.chat(model='mistral', messages=[{'role': "user", "content": prompt}])
    return response["response": response["message"][]]