# StudyBot

StudyBot was built as our capstone project at Kode with Klossy (Summer 2026), Group C3, and is an AI study companion that helps students learn Python. It features a built-in timer, music player, calculator, and notebook, so everything students need to study is on one page.

Original Space: 
[huggingface.co/spaces/kode-with-klossy/2.3-groupC3-capstone](https://huggingface.co/spaces/kode-with-klossy/2.3-groupC3-capstone)
(currently paused; see the demo video below)

## Demo:

Video: 
https://github.com/user-attachments/assets/bd2048dc-0d45-441c-8f63-80efc8163321

Chatbot explaining recursion in Python: 
<img width="1600" height="844" alt="chatbot" src="https://github.com/user-attachments/assets/9dbc44f3-47e5-4c9e-917c-ab5a973a8d85" />

Music tab:
<img width="1600" height="844" alt="music" src="https://github.com/user-attachments/assets/03693967-e992-42c8-a380-d0176ef3898b" />

Calculator tab:
<img width="1600" height="844" alt="calculator" src="https://github.com/user-attachments/assets/7d5e8e31-ae1f-4f86-959c-9deadfe80ecc" />

Notebook tab:
<img width="1600" height="844" alt="notebook" src="https://github.com/user-attachments/assets/ae11f0d7-f18d-48e2-a78b-15105b7775db" />

## Why we built it:

Many people see AI as a shortcut for skipping schoolwork, but we wanted to build a tool that would instead help students to understand hard concepts and become self-directed learners. A lot of people aren't sure where to start when they want to teach themselves something new, so StudyBot helps them explore a topic (in this version, it is Python) and find a study plan that works for them.

## Features:

The chatbot answers questions about Python and programming concepts using step-by-step explanations and code examples. It can also help build a personalized study plan. StudyBot also features a countdown timer, calculator, and notebook with a drawing canvas and notepad. Users can also paste a Spotify link to play study music without leaving the page.

## How we built it:

1. We started by building a general conversational chatbot. To reduce hallucinations, we decided to focus on one area, which we chose to be programming in Python.
2. Retrieval-augmented generation (RAG): We used the open-source textbook _Think Python_ as the knowledge base so that the model answers questions using the material instead of guessing.
3. We then added the timer, music player, calculator, and notebook.
4. Finally, we reorganized the layout and added our color scheme.

## How the RAG works:

1. First, we split the Python curriculum, which we used as our knowledge base, into short pieces, one per line.
2. Next, we turned each chunk into an embedding using a Sentence Transformers model (all-MiniLM-L6-v2) that converts each chunk into a list of numbers that represents its meaning.
3. Then, we scored each chunk against the question. When a user asks a question, the question is embedded the same way, and each chunk gets a relevance score using cosine similarity.
4. The three highest scoring chunks are added to the model's instructions so that it answers using the curriculum instead of guessing.

We used Python, Gradio, Hugging Face Spaces, Hugging Face Inference API (Qwen3-4B-Instruct), Sentence Transformers (all-MiniLM-L6-v2) and PyTorch for RAG to build StudyBot.

## Challenges:

1. At first, all the features (timer, music player, notebook, etc.) were stacked on top of each other on one long page. This made it inconvenient to navigate because the user would have to scroll to find each feature. To make it more streamlined, we created a tab for each tool.
2. We ran into errors such as a model not being supported by our enabled provider. Through this, we learned to read API error messages and switched to a supported model.
3. When we were building the countdown timer in Gradio, we needed to learn functions like divmod to convert seconds into minutes and seconds.

## My contributions:

1. I created the Python knowledge base file that the chatbot's RAG system searches to answer the user's questions accurately.
2. I worked on the countdown timer, notepad, and drawing notebook tabs.
3. I wrote the CSS that spreads the tabs evenly across the full width of the page and sets their background colors.
4. I reworked the calculator's layout including sizing the display and buttons so it fit cleanly on the page.

My commits appear under "Sonika Arnoori" (made through Hugging Face). You can also see them in the [original commit history on Hugging Face.](https://huggingface.co/spaces/kode-with-klossy/2.3-groupC3-capstone/commits/main?p=0)

## What's next

StudyBot currently specializes in Python, but we would like to expand its knowledge to other subjects like math, science, history, and English. Furthermore, our knowledge base uses the first edition of _Think Python_, which uses Python 2, and Python 2 is outdated. Using an up-to-date knowledge base will make our chatbot's answers more accurate.

## Team:

Built by Sonika Arnoori, Farah Balogun, Divija Khabe, & Aderoju Lala at Kode with Klossy.

## Credits

The chatbot's knowledge base is adapted from *Think Python: How to Think Like a Computer Scientist* (first edition) by Allen B. Downey, Green Tea Press, available free at [greenteapress.com/thinkpython](https://greenteapress.com/thinkpython/thinkpython.html). It is licensed under [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). We converted the book to plain text for use in our RAG system.






