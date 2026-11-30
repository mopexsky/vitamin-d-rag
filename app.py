import streamlit as st
import json
from sentence_transformers import SentenceTransformer
import math

st.title("Vitamin D3 RAG (поиск по смыслу)")
st.caption("Работает локально, без компиляторов и сложных баз")

@st.cache_data
def load_data():
    with open("chunks.json", "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

chunks = load_data()
model = get_model()

texts = [c["text"] for c in chunks]
st.write("Векторизую базу знаний (один раз при запуске)...")
db_embeddings = model.encode(texts, show_progress_bar=False)

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

question = st.text_input("Спроси про витамин D (например, про кости, иммунитет, пожилых):")
if st.button("Найти ответ"):
    if not question.strip():
        st.warning("Введите вопрос!")
        st.stop()
    
    q_emb = model.encode([question])[0]
    scores_with_idx = []
    for i, emb in enumerate(db_embeddings):
        s = cosine_similarity(q_emb, emb)
        scores_with_idx.append((s, i))
    
    scores_with_idx.sort(key=lambda x: x[0], reverse=True)
    top_3 = scores_with_idx[:3]
    
    st.subheader("Найденные фрагменты (контекст)")
    context_parts = []
    for score, idx in top_3:
        src = chunks[idx]["source"]
        txt = chunks[idx]["text"]
        st.write(f"**{src}** (схожесть: {score:.3f})")
        st.write(txt)
        context_parts.append(txt)
    
    context = "\n\n".join(context_parts)
    prompt = f"""Ты — ассистент по нутрициологии. Отвечай ТОЛЬКО по приведённому ниже контексту. Если в контексте нет нужной информации — скажи: «В базе знаний нет информации по этому вопросу». Не давай рекомендаций по дозировкам и лечению. Описывай только механизмы и выводы исследований.

Контекст:
{context}

Вопрос:
{question}
"""
    st.subheader("Готовый промпт для LLM")
    # Показываем не слишком много, чтобы не засорять экран
    preview_length = 1500
    preview = prompt[:preview_length] + ("\n... [промпт обрезан]" if len(prompt) > preview_length else "")
    st.code(preview)
    st.info("Скопируй этот промпт и отправь в любую LLM — получишь финальный ответ строго по твоим данным.")