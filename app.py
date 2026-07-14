import gradio as gr
from huggingface_hub import InferenceClient

# import libraries 
from sentence_transformers import SentenceTransformer
import torch

# read text 1 and save in variable


client = InferenceClient("Qwen/Qwen3-4B-Instruct-2507")

def respond(message, history):
    
    messages = [{"role": "system", "content": "You are a helpful chatbot that can teach Python and explain other coding concepts."}]
    
    if history:
        messages.extend(history)
        
    messages.append({"role": "user", "content": message})
    
    response = client.chat_completion(
        messages,
        temperature=0.2
    )
    
    return response.choices[0].message.content.strip()

chatbot = gr.ChatInterface(respond)

chatbot.launch()