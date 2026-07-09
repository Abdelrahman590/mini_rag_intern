# Retrieval-Augmented Generation (RAG) - Complete Guide

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg">
  <img src="https://img.shields.io/badge/Transformers-HuggingFace-yellow">
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-green">
  <img src="https://img.shields.io/badge/SentenceTransformers-Embeddings-orange">
</p>

---

# Overview

Retrieval-Augmented Generation (RAG) is an AI architecture that combines **Information Retrieval** with **Large Language Models (LLMs)** to generate accurate, context-aware answers.

Instead of relying only on the knowledge stored inside the language model, RAG first searches external documents and then uses the retrieved information to generate a response.

This approach significantly reduces hallucinations while enabling LLMs to answer questions about private or domain-specific documents.

---

# Why RAG?

Large Language Models have several limitations:

- Knowledge cutoff
- Hallucinations
- No access to private documents
- Cannot answer organization-specific questions

Example:

Question:

> What is the tuition fee for graduate students at THU University?

A normal LLM may not know.

A RAG system first searches the university handbook, retrieves the relevant section, then answers using the retrieved information.

---

# RAG Architecture

```text
                        User Question
                              │
                              ▼
                    Query Embedding Model
                              │
                              ▼
                      Query Vector
                              │
                              ▼
                     Vector Database
                 (FAISS / Pinecone / Chroma)
                              │
                     Similarity Search
                              │
                              ▼
                 Top-k Relevant Chunks
                              │
                              ▼
                  Prompt Construction
                              │
                              ▼
                  Large Language Model
                              │
                              ▼
                     Final Answer
```

---

# Complete Pipeline

```text
                 PDF / Documents
                        │
                        ▼
               Text Extraction
                        │
                        ▼
                Text Cleaning
                        │
                        ▼
                 Chunking Text
                        │
                        ▼
              Generate Embeddings
                        │
                        ▼
               Store in FAISS Index
                        │
────────────────────────────────────────────
                 User asks Question
                        │
                        ▼
            Convert Question to Embedding
                        │
                        ▼
             Similarity Search (FAISS)
                        │
                        ▼
             Retrieve Top-k Chunks
                        │
                        ▼
               Build Prompt
                        │
                        ▼
                  LLM Generation
                        │
                        ▼
                 Final Response
```

---

# Step 1 — Document Loading

Documents can come from:

- PDF
- DOCX
- HTML
- CSV
- TXT
- Database
- Web Pages

Example:

```python
text = extract_text_from_pdf("document.pdf")
```

Output:

```
Long text extracted from the PDF.
```

---

# Step 2 — Text Chunking

LLMs cannot process extremely long documents efficiently.

Therefore documents are divided into smaller chunks.

Example:

Original document

```
300 pages
```

↓

```
Chunk 1

Chunk 2

Chunk 3

...

Chunk N
```

Example code:

```python
chunks = chunk_text(text, chunk_size=300, overlap=50)
```

### Why Chunking?

Advantages

- Faster retrieval
- Better semantic search
- Less irrelevant information
- Lower token usage

---

# Step 3 — Embedding Generation

Each chunk is converted into a dense vector.

Example:

```
Chunk

↓

"The university offers scholarships."

↓

Embedding

↓

[0.25, -0.18, 0.71, ...]
```

Embedding models:

- all-MiniLM-L6-v2
- BGE
- E5
- MPNet
- Instructor

Example:

```python
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = model.encode(chunks)
```

---

# Step 4 — Vector Database

The embeddings are stored inside a vector database.

Popular choices:

- FAISS
- ChromaDB
- Pinecone
- Weaviate
- Milvus
- Qdrant

Example:

```python
index = faiss.IndexFlatL2(384)
index.add(embeddings)
```

Now the vector database contains

```
Chunk1 → Vector

Chunk2 → Vector

Chunk3 → Vector
```

---

# Step 5 — User Query

Example:

```
Does the university offer scholarships?
```

The question is also converted into an embedding.

```
Question

↓

Embedding

↓

[0.11,0.44,...]
```

---

# Step 6 — Similarity Search

FAISS compares the query vector with all document vectors.

```
Question Vector

↓

Compare

↓

Chunk1

Chunk2

Chunk3

Chunk4
```

Distances

| Chunk | Distance |
|--------|---------:|
|1|0.14|
|2|0.09|
|3|1.71|
|4|0.23|

The nearest chunks are selected.

---

# Step 7 — Retrieved Chunks

Example:

```
Chunk 1

Graduate students may receive research fellowships.

Chunk 2

Merit scholarships cover 25–100% tuition.
```

---

# Step 8 — Prompt Construction

The retrieved chunks are inserted into the prompt.

Example:

```
Context:

Graduate students may receive research fellowships.

Merit scholarships cover 25–100% tuition.

Question:

Is financial aid available?

Answer:
```

Good Prompt

```
You are a helpful assistant.

Answer ONLY using the provided context.

If the answer is not found inside the context,
reply:

"I don't have enough information in the provided document."

Context:
...

Question:
...

Answer:
```

---

# Step 9 — LLM Generation

The prompt is sent to the LLM.

Example:

```
Context

↓

LLM

↓

Answer
```

Output

```
Yes.

The document states that students can receive
merit scholarships, need-based grants,
and graduate research fellowships.
```

---

# Complete Architecture

```text
                     ┌──────────────────┐
                     │      PDF         │
                     └────────┬─────────┘
                              │
                              ▼
                  ┌─────────────────────┐
                  │ Extract Text        │
                  └────────┬────────────┘
                           │
                           ▼
                  ┌─────────────────────┐
                  │ Chunk Documents     │
                  └────────┬────────────┘
                           │
                           ▼
                  ┌─────────────────────┐
                  │ Embedding Model     │
                  └────────┬────────────┘
                           │
                           ▼
                  ┌─────────────────────┐
                  │ Vector Database     │
                  │      FAISS          │
                  └────────┬────────────┘
                           ▲
                           │
             Query Embedding│
                           │
                   User Question
                           │
                           ▼
                  ┌─────────────────────┐
                  │ Similarity Search   │
                  └────────┬────────────┘
                           │
                           ▼
                  ┌─────────────────────┐
                  │ Top-k Chunks        │
                  └────────┬────────────┘
                           │
                           ▼
                  ┌─────────────────────┐
                  │ Prompt Builder      │
                  └────────┬────────────┘
                           │
                           ▼
                  ┌─────────────────────┐
                  │ LLM                 │
                  └────────┬────────────┘
                           │
                           ▼
                  ┌─────────────────────┐
                  │ Final Answer        │
                  └─────────────────────┘
```

---

# Hallucination in RAG

Hallucination happens when the LLM generates information that does not exist in the retrieved context.

Example

Question

```
Does the university offer online programs?
```

Retrieved Context

```
Admissions

Scholarships

Graduate Programs
```

Wrong Answer

```
Yes, the university offers online programs.
```

Correct Answer

```
The provided document does not mention whether the university offers online programs.
```

---

# How to Reduce Hallucinations

### 1. Better Chunking

- Semantic chunking
- Paragraph chunking
- Section chunking

Instead of fixed word splitting.

---

### 2. Better Embedding Models

Examples

- BAAI/bge-base-en-v1.5
- intfloat/e5-base-v2
- all-mpnet-base-v2

---

### 3. Similarity Threshold

Reject irrelevant chunks.

Example

```python
if distance > threshold:
    return "No relevant information found."
```

---

### 4. Better Prompt Engineering

Always instruct the LLM to answer only from the context.

---

### 5. Use Instruction-Tuned Models

Better choices:

- FLAN-T5
- Phi-3
- Llama 3 Instruct
- Qwen 2.5 Instruct

Instead of GPT-2.

---

### 6. Re-ranking

Retrieve

Top 20

↓

Re-rank

↓

Best 5

↓

LLM

---

# Popular Vector Databases

| Database | Open Source | Cloud |
|-----------|------------|-------|
| FAISS | ✅ | ❌ |
| Chroma | ✅ | ❌ |
| Pinecone | ❌ | ✅ |
| Weaviate | ✅ | ✅ |
| Milvus | ✅ | ✅ |
| Qdrant | ✅ | ✅ |

---

# Popular Embedding Models

| Model | Dimension |
|---------|----------:|
| all-MiniLM-L6-v2 | 384 |
| MPNet | 768 |
| BGE Base | 768 |
| E5 Base | 768 |

---

# Advantages of RAG

- Reduces hallucinations
- Uses private documents
- Domain-specific QA
- Lower cost than fine-tuning
- Easy to update knowledge
- Explainable answers

---

# Limitations

- Retrieval quality affects answers
- Poor chunking reduces accuracy
- Bad embeddings lead to poor search
- More components than plain LLMs
- Additional latency

---

# Applications

- Chat with PDFs
- Enterprise Search
- Customer Support
- Medical Assistants
- Legal Document QA
- Academic Search
- Internal Knowledge Bases
- Research Assistants

---

# Technology Stack

- Python
- Hugging Face Transformers
- Sentence Transformers
- FAISS
- PyTorch
- LangChain (Optional)
- LlamaIndex (Optional)
- OpenAI / Ollama / Hugging Face Models

---

# Repository Structure

```
RAG/
│
├── data/
│   ├── pdfs/
│   └── processed/
│
├── embeddings/
│
├── index/
│
├── models/
│
├── src/
│   ├── extract.py
│   ├── chunk.py
│   ├── embed.py
│   ├── faiss_index.py
│   ├── retrieve.py
│   ├── prompt.py
│   └── generate.py
│
├── notebook.ipynb
│
├── requirements.txt
│
└── README.md
```

---

# References

- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020)
- FAISS Documentation
- Sentence Transformers Documentation
- Hugging Face Transformers
- LangChain Documentation
