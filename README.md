# AmigoAI Project: RAG Mini-System & Sentiment Classifier

## Overview

This repository contains two main components:

1. **Part A: RAG Mini-System**  
   A lightweight Retrieval-Augmented Generation (RAG) system that answers questions based on a local document corpus (`docs.jsonl`). Answers are concise, factual, and grounded in the provided text.

2. **Part B: Sentiment Classifier**  
   A RoBERTa-based sentiment classifier trained on a small dataset. It predicts positive or negative sentiment for input text.

Both systems are designed to run locally on CPU/GPU and do not require internet during execution.

---

## Folder Structure

```
AI_PROJECT/
├─ data/
│  ├─ corpus/
│  │  ├─ docs.jsonl
│  │  └─ questions.json
│  ├─ sentiment/
│  │  ├─ train.csv
│  │  ├─ dev.csv
│  │  └─ test.csv
│  └─ config.json
├─ submissions/
│  ├─ rag_answers.json
│  └─ sentiment_test_predictions.csv
├─ src/
│  ├─ rag_answer.py
│  └─ train.py
├─ RAG_README.md
├─ MODEL_CARD.md
├─ README.md
└─ requirements.txt
```

---

## Setup Instructions

1. **Clone the repository** and navigate into the project folder:

```bash
git clone <repository_url>
cd AI_PROJECT
```

2. **Create and activate a Python environment**:

```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

---

## Part A: RAG Mini-System

### Description
- Uses **embedding-based retrieval** with `sentence-transformers/all-MiniLM-L6-v2`.  
- Each document is split into 200-word overlapping chunks (40-word overlap).  
- The **top 3 most relevant chunks** are retrieved per question.  
- Best-sentence extraction is used to generate concise answers.  
- Anti-hallucination measures:
  - Answer only if found in retrieved chunks.
  - Limit answers to ≤ 800 characters or 2 sentences.
  - Output “No relevant answer found” if no match is found.

### Run Steps

```bash
python src/rag_answer.py
```

### Output
- Answers are saved to `submissions/rag_answers.json`.

### Experiment Notes
- Compared **chunk sizes**:
  - 100-word chunks sometimes missed context.
  - 200-word chunks gave better coverage and context.
- Compared **BM25 vs embeddings**:
  - BM25 works for keyword matches but fails on paraphrased questions.
  - Embeddings improved semantic matching and reduced irrelevant answers.
- Known failure:
  - Some answers were repeated for multiple questions due to overlapping chunks. Future improvements: deduplication or diversity ranking.

---

## Part B: Sentiment Classifier

### Description
- Uses **RoBERTa-base** for sequence classification.
- Preprocessing:
  - Lowercasing text.
  - Remove emojis, URLs, mentions, and special characters.
- Fine-tunes all layers of RoBERTa with **class weights** to balance the dataset.
- Predicts sentiment label: 0 → negative, 1 → positive.

### Run Steps

```bash
python src/train.py
```

### Output
- Predictions for the test set are saved to:

```
submissions/sentiment_test_predictions.csv
```

- CSV format:

```
text,label
"tbh camera is blurry acme fitness band microphone is ok microphone",0
"overall byteworks drone camera is outstanding esp gps",1
...
```

### Dev Set Performance
- Accuracy: 0.8958
- Confusion Matrix:
  - True Negatives: 23
  - False Positives: 5
  - True Positives: 20
  - False Negatives: 0
- Classification report:
  - Class 0: Precision 1.0, Recall 0.82, F1 0.90
  - Class 1: Precision 0.80, Recall 1.0, F1 0.89

---

## Notes
- Do not modify the `data/` folder; scripts read data from it.
- CPU-friendly embeddings (`all-MiniLM-L6-v2`) and a small transformer (RoBERTa-base) are used.
- Both systems are designed for lightweight, local execution.
- Ensure `submissions/` folder exists for output files.

---

## Deliverables
1. `submissions/rag_answers.json`
2. `submissions/sentiment_test_predictions.csv`
3. `RAG_README.md`
4. `MODEL_CARD.md`
5. `src/rag_answer.py` and `src/train.py`
6. `requirements.txt`
7. `README.md` (this file)

---

This README provides **end-to-end instructions** to set up, run, and obtain outputs for the AmigoAI project.

