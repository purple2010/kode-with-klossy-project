import gradio as gr
from huggingface_hub import InferenceClient

# import libraries 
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
    top_chunks.append(text_chunks[i])

  return top_chunks

#client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")
client = InferenceClient("Qwen/Qwen3-4B-Instruct-2507")

def respond(message, history):
    # If history is None, initialize it as an empty list
    if history is None:
        history = []

    top_chunks = get_top_chunks(
        message,
        chunk_embeddings,
        cleaned_chunks
    )
    context = "\n".join(top_chunks)
    messages = [{"role": "system", "content": f"You are a helpful chatbot that can teach Python and explain other coding concepts. Use the following knowledge base when answering. Knowledge Base:{context}. If the answer is not contained in the knowledge base, you may use your own knowledge."}]
    
    # Convert Gradio history into model history format
    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
        
    messages.append({"role": "user", "content": message})
    
    response = client.chat_completion(
        messages,
        temperature=0.2
    )
    
    bot_reply = response.choices[0].message.content.strip()

    # Append new message pair to history
    history = history + [(message, bot_reply)]
    return history



spotify_widget = """
<iframe style="border-radius:12px"
src="https://open.spotify.com/embed/playlist/37i9dQZF1DXc8kgYqQLMfH?utm_source=generator"
width="300" height="152" frameBorder="0"
allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture">
</iframe>
"""

with gr.Blocks() as demo:
    gr.Markdown("# Study Bot")

    with gr.Row():
        chatbot = gr.Chatbot(label="Study Bot")
        gr.HTML(spotify_widget)

    msg = gr.Textbox(label="Ask me anything!")
    msg.submit(respond, [msg, chatbot], chatbot)

demo.launch()