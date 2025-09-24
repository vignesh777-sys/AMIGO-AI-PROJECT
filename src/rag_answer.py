#!/usr/bin/env python3
"""
Minimized RAG mini-system with config.json, embeddings/BM25, extractive + optional LLM.
"""
import argparse, json, re
from pathlib import Path

# -------------------------
# Utilities
# -------------------------
def load_docs(docs_path):
    return {json.loads(l)["id"]: json.loads(l).get("text", "") for l in open(docs_path, "r", encoding="utf-8") if l.strip()}

def chunk_text(text, max_words=200, overlap=40):
    words = text.split()
    if len(words) <= max_words: return [text.strip()]
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i+max_words]).strip())
        i += max_words - overlap
    return chunks

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
def sentence_split(text): return [s.strip() for s in _SENT_RE.split(text) if s.strip()] or [text.strip()]

def load_config(path):
    return json.load(open(path, "r", encoding="utf-8"))

# -------------------------
# Retrievers
# -------------------------
class EmbeddingsRetriever:
    def __init__(self, chunks, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        import numpy as np
        self.model, self.np, self.chunks = SentenceTransformer(model_name), np, chunks
        self.embeddings = self.model.encode([c["text"] for c in chunks], convert_to_numpy=True, normalize_embeddings=True)
    def retrieve(self, query, top_k=3):
        sims = self.embeddings @ self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).T
        idx = sims.squeeze().argsort()[::-1][:top_k]
        return [{**self.chunks[i], "score": float(sims[i])} for i in idx]

# -------------------------
# Answer generation
# -------------------------
def best_sentence(retrieved, question, max_sentences=2):
    q_tokens, best, score = set(re.findall(r"\w+", question.lower())), None, -1
    for c in retrieved:
        for s in sentence_split(c["text"]):
            s_tokens = set(re.findall(r"\w+", s.lower()))
            sc = len(q_tokens & s_tokens)
            if sc > score: best, score = s, sc
    if score <= 0: return "No relevant answer found."
    for c in retrieved:
        sents = sentence_split(c["text"])
        if best in sents:
            idx = sents.index(best)
            extra = " " + sents[idx + 1] if max_sentences > 1 and idx + 1 < len(sents) else ""
            return (best + extra)[:800]
    return best[:800]

def generate_with_llm(question, context, llm_model=None):
    if not llm_model: return context
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer, model = AutoTokenizer.from_pretrained(llm_model), AutoModelForCausalLM.from_pretrained(llm_model)
        prompt = f"Use ONLY the following context to answer concisely.\nContext: {context}\nQuestion: {question}\nAnswer:"
        output = model.generate(**tokenizer(prompt, return_tensors="pt"), max_new_tokens=100)
        answer = tokenizer.decode(output[0], skip_special_tokens=True)
        return answer.split(".")[0] + "." if "." in answer else answer[:300]
    except: return context

# -------------------------
# Main RAG runner
# -------------------------
def run_rag(data_root, out_path, retriever_method="embeddings", top_k=3, chunk_size=200, chunk_overlap=40, use_llm=False, llm_model=None):
    data_root = Path(data_root)
    questions, docs = json.load(open(data_root / "corpus" / "questions.json", encoding="utf-8")), load_docs(data_root / "corpus" / "docs.jsonl")
    chunks = [{"doc_id": d, "chunk_id": i, "text": ch} for d, t in docs.items() for i, ch in enumerate(chunk_text(t, chunk_size, chunk_overlap))]
    
    retriever = EmbeddingsRetriever(chunks) if retriever_method=="embeddings" else __import__("rank_bm25").BM25Okapi([c["text"].lower().split() for c in chunks])
    if retriever_method != "embeddings":
        class BM25Wrapper:
            def __init__(self, bm25, chunks): self.bm25, self.chunks = bm25, chunks
            def retrieve(self, q, top_k=3): s = self.bm25.get_scores(q.lower().split()); r = sorted(range(len(s)), key=lambda i: s[i], reverse=True)[:top_k]; return [{**self.chunks[i], "score": float(s[i])} for i in r]
        retriever = BM25Wrapper(retriever, chunks)

    answers = []
    for q in questions:
        retrieved = retriever.retrieve(q["question"], top_k=top_k)
        context = " ".join([c["text"] for c in retrieved])
        ans = generate_with_llm(q["question"], context, llm_model) if use_llm else best_sentence(retrieved, q["question"])
        answers.append({"id": q["id"], "question": q["question"], "answer": ans or "No relevant answer found."})

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(answers, open(out_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"✅ Wrote {len(answers)} answers to {out_path}")

# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config_path", default="./config.json")
    p.add_argument("--data_root"); p.add_argument("--out_path", default="./submissions/rag_answers.json")
    p.add_argument("--retriever", choices=["bm25","embeddings"]); p.add_argument("--top_k", type=int)
    p.add_argument("--chunk_size", type=int, default=200); p.add_argument("--chunk_overlap", type=int, default=40)
    p.add_argument("--use_llm", action="store_true"); p.add_argument("--llm_model")
    args = p.parse_args()
    cfg = load_config(args.config_path)
    run_rag(
        data_root=args.data_root or cfg.get("data_root","./data"),
        out_path=args.out_path,
        retriever_method=args.retriever or "embeddings",
        top_k=args.top_k or cfg.get("rag",{}).get("topics",3),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        use_llm=args.use_llm,
        llm_model=args.llm_model
    )
