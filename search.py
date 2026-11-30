from sentence_transformers import SentenceTransformer
import json
import math

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [c["text"] for c in chunks]
print("Векторизую базу знаний (это займёт минуту)...")
db_embeddings = model.encode(texts, show_progress_bar=True)

def search_top_k(query, k=3):
    q_emb = model.encode([query])[0]
    scores = []
    for i, emb in enumerate(db_embeddings):
        score = cosine_similarity(q_emb, emb)
        scores.append((score, i))
    scores.sort(key=lambda x: x[0], reverse=True)
    top = scores[:k]
    return [(texts[i], s, chunks[i]["source"]) for s, i in top]

if __name__ == "__main__":
    q = "Как витамин D влияет на кости и риск переломов?"
    results = search_top_k(q)
    print("\nТоп‑3 релевантных фрагмента:")
    for i, (text, score, source) in enumerate(results, 1):
        print(f"\n{i}. Источник: {source}, схожесть: {score:.3f}")
        print(text)