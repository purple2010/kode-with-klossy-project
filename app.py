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
    messages = [{"role": "system", "content": f"You are a helpful chatbot that can teach Python, explain other coding concepts, give useful tips on how to study and make study timetable according to users needs. Use the following knowledge base when answering. Knowledge Base:{context}. If the answer is not contained in the knowledge base, you may use your own knowledge."}]
    
    if history:
        messages.extend(history)
        
    messages.append({"role": "user", "content": message})
    
    response = client.chat_completion(
        messages,
        temperature=0.2
    )
    
    return response.choices[0].message.content.strip()

spotify_widget = """
<iframe style="border-radius:12px"
src="https://open.spotify.com/embed/playlist/37i9dQZF1DWVceT0UosQME?si=Bipba0xYSJKrfJu6zNMUvg&nd=1&dlsi=7b06e1400f15475a"
width="100%" height="400" frameBorder="0"
allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture">
</iframe>
"""
def update_music(url):

    if "spotify.com" in url:
        embed_url = url.replace(
            "open.spotify.com",
            "open.spotify.com/embed"
        )
        embed_url += "?utm_source=generator&cache=" + str(time.time())
        return f"""
        <iframe 
        style="border-radius:12px"
        src="{embed_url}"
        width="100%"
        height="400"
        frameBorder="0"
        allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture">
        </iframe>
        """
    else:
        return """
        <h3>❌ Please enter a valid Spotify link</h3>
        """

css = """
body {
    background: #511b96 !important;
}
.gradio-container {
    background: #a2c8f5 !important;
    margin: auto !important;
}
h1, h2, h3, p, label {
    color: #1a3d96 !important;
}
.study-btn button {
    background: #d6baff !important;
    color: #1a3d96 !important;
}
textarea{
    background:#a2c8f5 !important;
    color: #1a3d96 !important;
}
.message.bot {
    background: #7ca9de !important;
}
.message.user {
    background: #d6baff!important;
}
#studybot-chat,
#studybot-chat .wrap,
#studybot-chat .bubble-wrap {
    background: #ffffff !important;
}
.block {
    background: #d6baff !important;
}
.tab-container {
    display: flex !important;
    justify-content: space-between !important;
    width: 100% !important;
}
.tabs {
    width: 100% !important;
}
.tab-container > * {
    flex: 1 !important;
    display: flex !important;
    justify-content: center !important;
    text-align: center !important;
}
"""
with gr.Blocks(
    css=css,
    fill_width=False
) as demo:

    with gr.Tab("Chatbot", elem_classes="study-btn"):
        gr.Markdown("# 📚 StudyBot")

        example_prompts = ["What's the difference between a list and a tuple?","Explain recursion with an example.","Help me debug this Python error."]

        gr.ChatInterface(fn=respond, examples=example_prompts, chatbot=gr.Chatbot(elem_id="studybot-chat"))


    with gr.Tab("Timer", elem_classes="study-btn"):
        gr.Markdown("# ⏲️ Countdown Timer")
        min_input = gr.Number(label="Duration (minutes)", value=1, precision=0)
        with gr.Row(scale=1):
            start_btn = gr.Button("▶ Start")
            pause_btn = gr.Button("⏸ Pause/Resume")
            reset_btn = gr.Button("🔄 Reset")

        timer_display = gr.Textbox(label="Timer",value="00:00", interactive=False)

        remaining_min = gr.State(0)
        original_min = gr.State(0)
        running = gr.State(False)

        timer = gr.Timer(1)

        def start(minutes):
            seconds = int(minutes * 60)
            return (
                f"{seconds//60:02d}:{seconds%60:02d}",
                seconds,
                seconds,
                True
            )

        def ticking(seconds, running):
            if not running:
                return (
                    gr.update(),
                    seconds,
                    running
                )

            if seconds <= 0:
                return (
                    "Time's up!",
                    0,
                    False
                )

            seconds -= 1

            return (
                f"{seconds//60:02d}:{seconds%60:02d}",
                seconds,
                True
            )

        def pause(running):
            return not running

        def reset(original):
            return (
                f"{original//60:02d}:{original%60:02d}",
                original,
                False
            )

        start_btn.click(start, inputs=min_input, outputs=[timer_display,remaining_min,original_min,running])

        pause_btn.click(pause,inputs=running,outputs=running)

        reset_btn.click(reset,inputs=original_min,outputs=[timer_display,remaining_min,running])
        
        timer.tick(ticking,inputs=[remaining_min,running],outputs=[timer_display,remaining_min,running])
    
    with gr.Tab("Music", elem_classes="study-btn"):

        gr.Markdown("## 🎵 Music")
        music_url = gr.Textbox(label="Enter Spotify URL", placeholder="Paste a song, album, or playlist link here...")
        music_player = gr.HTML()
        music_url.change(update_music,inputs=music_url,outputs=music_player)
        gr.HTML(spotify_widget)
    
    with gr.Tab("Calculator"):
            
        gr.Markdown("## 🧮 Calculator")
        
        display = gr.Textbox(
            value="",
            show_label=False,
            interactive=False,
            elem_id="calc-display"
        )

        expression = gr.State("")

        def press(value, current):
            current += value
            return current, current

        def clear():
            return "", ""

        def backspace(current):
            current = current[:-1]
            return current, current

        def calculate(current):
            try:
                answer = str(eval(current))
                return answer, answer
            except:
                return "Error", ""

        with gr.Row():
            clear_btn = gr.Button("C")
            back_btn = gr.Button("⌫")
            divide_btn = gr.Button("÷")

        with gr.Row():
            btn7 = gr.Button("7")
            btn8 = gr.Button("8")
            btn9 = gr.Button("9")
            mult_btn = gr.Button("×")

        with gr.Row():
            btn4 = gr.Button("4")
            btn5 = gr.Button("5")
            btn6 = gr.Button("6")
            minus_btn = gr.Button("−")

        with gr.Row():
            btn1 = gr.Button("1")
            btn2 = gr.Button("2")
            btn3 = gr.Button("3")
            plus_btn = gr.Button("+")

        with gr.Row():
            btn0 = gr.Button("0")
            dot_btn = gr.Button(".")
            equal_btn = gr.Button("=", variant="primary")

        btn0.click(lambda s: press("0", s), expression, [display, expression])
        btn1.click(lambda s: press("1", s), expression, [display, expression])
        btn2.click(lambda s: press("2", s), expression, [display, expression])
        btn3.click(lambda s: press("3", s), expression, [display, expression])
        btn4.click(lambda s: press("4", s), expression, [display, expression])
        btn5.click(lambda s: press("5", s), expression, [display, expression])
        btn6.click(lambda s: press("6", s), expression, [display, expression])
        btn7.click(lambda s: press("7", s), expression, [display, expression])
        btn8.click(lambda s: press("8", s), expression, [display, expression])
        btn9.click(lambda s: press("9", s), expression, [display, expression])
        plus_btn.click(lambda s: press("+", s), expression, [display, expression])
        minus_btn.click(lambda s: press("-", s), expression, [display, expression])
        mult_btn.click(lambda s: press("*", s), expression, [display, expression])
        divide_btn.click(lambda s: press("/", s), expression, [display, expression])
        dot_btn.click(lambda s: press(".", s), expression, [display, expression])
        clear_btn.click(clear, outputs=[display, expression])
        back_btn.click(backspace, expression, [display, expression])
        equal_btn.click(calculate, expression, [display, expression])

    with gr.Tab("Notebook"):

        gr.Markdown("## 📝 Drawing Book")

        drawing = gr.ImageEditor(
            label="Draw here",
            elem_id="drawing-board"
        )

        gr.Markdown("---")
        gr.Markdown("## 📝 Notepad")
        notepad = gr.TextArea(label="Type your notes")
            

demo.launch(theme=gr.themes.Soft())