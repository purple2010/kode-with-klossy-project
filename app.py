import gradio as gr
from huggingface_hub import InferenceClient

# import libraries 
from sentence_transformers import SentenceTransformer
import torch
import time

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


client = InferenceClient("Qwen/Qwen3-4B-Instruct-2507")

def respond(message, history):
    top_chunks = get_top_chunks(
        message,
        chunk_embeddings,
        cleaned_chunks
    )
    context = "\n".join(top_chunks)
    messages = [{"role": "system", "content": f"You are a helpful chatbot that can teach Python and explain other coding concepts. Use the following knowledge base when answering. Knowledge Base:{context}. If the answer is not contained in the knowledge base, you may use your own knowledge."}]
    
    if history:
        messages.extend(history)
        
    messages.append({"role": "user", "content": message})
    
    response = client.chat_completion(
        messages,
        temperature=0.2
    )
    
    return response.choices[0].message.content.strip()

def calculate(a, op, b):
    try:
        if op == "+":
            return a + b
        elif op == "-":
            return a - b
        elif op == "*":
            return a * b
        elif op == "/":
            if b == 0:
                return "Cannot divide by zero"
            return a / b
    except:
        return "Error"

spotify_widget = """
<iframe style="border-radius:12px"
src="https://open.spotify.com/embed/playlist/37i9dQZF1DXc8kgYqQLMfH?utm_source=generator"
width="100%" height="100vh" frameBorder="0"
allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture">
</iframe>
"""

with gr.Blocks() as demo:
    # with gr.Tab():
        with gr.Tab("Chatbot"):
            gr.Markdown("# 📚 StudyBot")
            gr.ChatInterface(respond)

        with gr.Tab("Timer"):
            gr.Markdown("## ⏱ Timer")
            minutes_input = gr.Number(label="Duration (in minutes)", value=1, precision=0)
            

            with gr.Row():
                
                start = gr.Button("▶")

                pause = gr.Button("⏸")

                reset = gr.Button("🔄")
            timer_display = gr.Textbox(label="Timer", value="00:00")

            def run_countdown(minutes):
                total_seconds = int(minutes * 60)
                while total_seconds >= 0:
                    mins, secs = divmod(total_seconds, 60)
                    yield f"{mins:02d}:{secs:02d}"
                    time.sleep(1)
                    total_seconds -= 1
                yield "Time's up!"

            start.click(run_countdown, inputs=minutes_input, outputs=timer_display)

        with gr.Tab("Music"):

            gr.Markdown("## 🎵 Music")
            gr.HTML(spotify_widget)
    
        with gr.Tab("Calculator"):
            
            gr.Markdown("## 🧮 Calculator")

            num1 = gr.Number(label="First")

            op = gr.Dropdown(
                ["+","-","*","/"],
                value="+"
            )
            num2 = gr.Number(label="Second")

            result = gr.Textbox(label="Answer")

            calc = gr.Button("Calculate")

            calc.click(
                calculate,
                [num1, op, num2],
                result
            )

        with gr.Tab("Notebook"):

            gr.Markdown("## 📝 Drawing Book")

            drawing = gr.ImageEditor(
                label="Draw here"
            )

            gr.Markdown("---")
            gr.Markdown("## 📝 Notepad")
            notes = gr.TextArea(label="Type your notes...")
            

demo.launch()