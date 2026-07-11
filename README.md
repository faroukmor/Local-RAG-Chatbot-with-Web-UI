# How It Works (The Engineering)
Instead of relying on heavy frameworks, this system manually implements the core RAG pipeline:

Ingestion: Reads .txt files and converts them into 768-dimensional vectors using nomic-embed-text via Ollama's raw HTTP API.
Retrieval: When a user asks a question, it calculates the Cosine Similarity mathematically using NumPy to find the most semantically relevant document.
Generation: Feeds the retrieved context strictly to qwen2.5:3b to generate a grounded answer.
# Tech Stack
Math: numpy (Manual Cosine Similarity)
APIs: urllib (Direct HTTP calls to Ollama)
LLM: ollama (Python bindings)
UI: gradio (Web Interface)
# How to Run
Ensure Ollama is running and pull the models:
ollama pull nomic-embed-textollama pull qwen2.5:3b
Install dependencies:
```bash

pip install -r requirements.txt
```
Add your .txt files to the knowledge/ folder.
Run the app:
```bash

python app.py
```
Open the local URL provided in the terminal to use the Web UI.