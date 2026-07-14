import gradio as gr
from huggingface_hub import InferenceClient

# import libraries 
!pip install -q sentence-transformers
from sentence_transformers import SentenceTransformer
import torch

# read text 1 and save in variable
with open("python_knowledge_base1.txt", "r", encoding="utf-8") as file:
  python_text1 = file.read()

# function to preprocess text
def preprocess(text):
  
  cleaned_text = text.strip()

  chunks = cleaned_text.split("\n")

  cleaned_chunks = []

  for c in chunks:
    stripped_chunk = c.strip()
    if len(stripped_chunk) > 0:
      cleaned_chunks.append(stripped_chunk)

  return cleaned_chunks

cleaned_chunks = preprocess(python_text1)

model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(text_chunks):
  chunk_embeddings = model.encode(text_chunks, convert_to_tensor=True)
  return chunk_embeddings

chunk_embeddings = create_embeddings(cleaned_chunks)

def get_top_chunks(query, chunk_embeddings, text_chunks):
  query_embedding = model.encode(query, convert_to_tensor=True)

  query_embedding_normalized = query_embedding / query_embedding.norm()

  chunk_embeddings_normalized = chunk_embeddings / chunk_embeddings.norm(dim=1, keepdim=True)

  similarities = torch.matmul(chunk_embeddings_normalized, query_embedding_normalized) 

  top_indices = torch.topk(similarities, k=3).indices

  top_chunks = []

  for i in top_indices:
    top_chunks.append(text_chunks)

  return top_chunks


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