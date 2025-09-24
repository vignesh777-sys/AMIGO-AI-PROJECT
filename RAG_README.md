# RAG Mini-System Readme

## Retrieval Method

We built a lightweight **embedding-based retriever** using `sentence-transformers/all-MiniLM-L6-v2`. Each document from `docs.jsonl` was divided into **200-word chunks with a 40-word overlap**. For each question, the **top 3 chunks** most semantically similar to the query were retrieved.

This method was chosen over TF-IDF or BM25 because embeddings capture **semantic similarity**, allowing the system to retrieve relevant content even for paraphrased or less keyword-specific questions.

## Answer Generation

We used a **best-sentence extraction** approach to generate concise answers from retrieved chunks:

- The sentence with the highest overlap of question keywords was selected.
- Optional **small local LLM** support is included for richer generation, but the default relies on extractive answers to remain lightweight.
- Generated answers are short and factual, grounded in retrieved content.

## Measures to Prevent Hallucinations

- Only sentences from the top retrieved chunks were used.
- Answers are limited to **two consecutive sentences or 800 characters**.
- LLM prompting instructs: **“use only the provided context to answer”**.
- The system outputs **“No relevant answer found”** if no matching sentence is detected.

These steps ensure that every response is **rooted in the original documents**, preventing fabricated content.

## Experiments and Observations

- **Chunk size comparison**:  
  - 100-word chunks → sometimes insufficient context, missing information.  
  - 200-word chunks → better coverage, improved answer quality.

- **Retriever comparison**:  
  - **BM25** → works well for keyword-matching questions, but fails on paraphrased queries.  
  - **Embeddings** → consistently retrieves semantically relevant sentences, reducing irrelevant responses.

## Failure Case

- Question: `"State a key feature of LyraVision."`  
- Observation: Some retrieved answers were repeated for multiple questions due to overlapping chunks.  
- Next steps: Apply **diversity ranking or deduplication** to reduce repetition and improve answer variety.

