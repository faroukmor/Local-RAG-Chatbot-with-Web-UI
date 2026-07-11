import numpy as np
import urllib.request
import json
import ollama
from pathlib import Path
import gradio

MODEL_NAME = 'qwen2.5:3b'


def get_embedding(text):
    
    url = "http://localhost:11434/api/embeddings"
    data = json.dumps({"model": "nomic-embed-text", "prompt": text}).encode('utf-8')


    try:
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            
            
            embedding = result["embedding"]
            
            return np.array(embedding)
            
    except Exception as e:
        print(f"Error: {e}")


def cosine_similarity(v1, v2): # CS(v1, v2) = v1 . v2 / ||v1|| × ||v2||
    dot_product = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2) 
    return dot_product / (norm1 * norm2)

def load_data(folder_path):
    knowledge_base = []
    
    for file_path in folder_path.iterdir():
        
        if file_path.is_file():
            if(file_path.suffix == ".txt"):
                content = file_path.read_text(encoding="utf-8")
                knowledge_base.append((content, get_embedding(content)))

    return knowledge_base

def get_closed_word(user_input, knowledge_base):
    
    query_embed = get_embedding(user_input)

    max_similarity = -1.0
    closed_word = ""

    for knowledge in knowledge_base:
        similarity = cosine_similarity(query_embed,knowledge[1])
        if similarity > max_similarity:
            max_similarity = similarity
            closed_word = knowledge[0]
    return closed_word


folder_path = Path("knowledge")
knowledge_base = load_data(folder_path)

def chat_function(user_input):
    
    closed_word = get_closed_word(user_input, knowledge_base)

    messages = [
            {
                "role": "system",
                "content": "أنت مساعد ذكي. أجب على سؤال المستخدم بناءً على هذه الفقرة فقط. إذا لم تكن الإجابة في الفقرة قل لا أعرف.\n\nالفقرة: " + closed_word
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

    response = ollama.chat(model=MODEL_NAME, messages=messages)
    model_response = response['message']['content']

    return model_response



interface = gradio.Interface(
    fn=chat_function, 
    inputs=gradio.Textbox(label="سؤالك", placeholder="اسألني عن أي شيء موجود في ملفات المعرفة...", lines=3), 
    outputs=gradio.Textbox(label="إجابة المساعد الذكي", lines=6),
    title="مساعد RAG المحلي",
    description="نظام ذكي يبحث في ملفاتك المحلية ويُجيب بناءً عليها دون هلوسة."
)

interface.launch()