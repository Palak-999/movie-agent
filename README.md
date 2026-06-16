# 🎬 AI Movie Recommendation Agent

An intelligent movie recommendation system built with **LangGraph**, **LangChain**, **Ollama**, and **FAISS** that understands natural language queries and provides context-aware movie recommendations through a **ReAct (Reason → Act → Observe → Answer)** workflow.

---

## 🚀 Overview

Traditional movie recommenders rely heavily on keyword matching and predefined filters.

This project takes a different approach by combining:

* Semantic vector search
* ReAct agent reasoning
* Local LLM inference
* Dynamic tool selection

allowing users to ask queries like:

> "I'm looking for a movie about surviving in space."

and receive meaningful recommendations based on concepts rather than exact keywords.

---

## ✨ Features

* 🧠 ReAct Agent Architecture
* 🔍 Semantic Movie Search using FAISS
* 🎬 Title-based Search
* 📂 Genre-based Search
* 🤖 Local LLM Inference with Ollama + Llama 3.2
* 🔗 Stateful Workflows with LangGraph
* 📊 Structured Data Management with Pandas
* ⚡ Natural Language Understanding
* ✅ Context-aware Recommendations

---

## 🏗 Architecture

```text
                    User Query
                         │
                         ▼
              ┌────────────────────┐
              │     LangGraph       │
              │    ReAct Agent      │
              └────────────────────┘
                         │
                         ▼
                 Llama 3.2 (Ollama)
                         │
          ┌──────────────┼──────────────┐
          │              │              │
          ▼              ▼              ▼

  Title Search      Genre Search    Semantic Search
                                      (FAISS +
                                Sentence Transformers)

          │              │              │
          └──────────────┼──────────────┘
                         ▼
                 Retrieved Movies
                         ▼
                Agent Reasoning Loop
            (Think → Act → Observe)
                         ▼
                 Final Recommendation
```

---

## 🔄 ReAct Workflow

```text
Thought
   ↓
Choose Tool
   ↓
Execute Tool
   ↓
Observe Results
   ↓
Generate Response
```

or

```text
Reason → Act → Observe → Answer
```

---

## 🛠 Tech Stack

### LLM

* Ollama
* Llama 3.2

### Agent Framework

* LangChain
* LangGraph

### Vector Database

* FAISS

### Embedding Model

* Sentence Transformers

### Data Processing

* Pandas

### Language

* Python

---

## 📂 Project Structure

```bash
movie-recommendation-agent/
│
├── data/
│   └── movies.csv
│
├── vectorstore/
│   └── faiss_index/
│
├── tools/
│   ├── title_search.py
│   ├── genre_search.py
│   └── semantic_search.py
│
├── app.py
├── requirements.txt
├── README.md
└── demo.mp4
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/movie-recommendation-agent.git

cd movie-recommendation-agent
```

### Create Virtual Environment

```bash
conda create -n movie-agent python=3.11

conda activate movie-agent
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Start Ollama

```bash
ollama run llama3.2
```

---

## ▶️ Run Project

```bash
python app.py
```

---

## Example Queries

### Query

```text
I want a movie about surviving in space.
```

### Recommendation

```text
1. Interstellar
2. Gravity
3. The Martian
```

---

### Query

```text
Suggest a mind-bending science fiction movie.
```

### Recommendation

```text
1. Inception
2. Arrival
3. Tenet
```

---

## Challenges Solved

* Preventing hallucinations
* Designing effective tools
* Dynamic tool selection
* Context management
* Grounding responses with retrieval
* Semantic understanding beyond keyword matching

---

## Key Learnings

Building AI agents is more than connecting APIs.

This project reinforced the importance of:

* Tool design
* Prompt engineering
* Agent reasoning
* Retrieval grounding
* Context management
* Structured workflows

---

## Future Improvements

* Multi-agent architecture
* Memory-enabled conversations
* Hybrid search (keyword + semantic)
* Web interface with Streamlit
* Reranking models
* User feedback loop
* Recommendation explanations

---

## License

MIT License

---

⭐ If you found this project useful, consider giving the repository a star!
