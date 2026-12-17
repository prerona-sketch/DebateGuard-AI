# DebateGuard-AI 🛡️

**An explainable multi-agent debate system with memory masking, voice interaction, and Retrieval-Augmented Generation (RAG).**

DebateGuard-AI is an AI-powered platform where multiple LLM agents debate a given question from different perspectives. It helps users understand not only the final discussion but also how agents select, retain, and discard information during the debate.

The platform combines multi-agent collaboration, subjective memory masking, debate history, and evidence-based retrieval to make AI debates more transparent and explainable.

## 🚀 Key Features

### 1. Live Multi-Agent Debate
- Three AI agents participate in a structured debate.
- Each agent has a distinct role:
  - **Strategist:** Develops arguments supporting a position.
  - **Sceptic:** Challenges assumptions and identifies weaknesses.
  - **Verifier:** Examines claims and evaluates reasoning.
- Supports multi-round discussions.
- Displays agent responses during the debate.

### 2. Subjective Memory Masking
- Demonstrates how agents retain or discard information.
- Provides visibility into memory-selection decisions.
- Helps analyze how memory affects subsequent debate rounds.

### 3. Ask the Debate Logs (RAG)
- Ask questions about previous debates.
- Retrieve relevant information from saved debate logs.
- Uses hybrid retrieval combining BM25 keyword search and semantic search.
- Includes reranking to prioritize relevant evidence.
- Provides citations identifying the question, round, and agent associated with retrieved evidence.

### 4. Voice Interaction
- Supports voice input through speech transcription.
- Allows users to interact with the debate system using spoken input.

### 5. Debate History and Analytics
- Saves debate sessions as JSON records.
- Provides access to previous debate information.
- Includes agent performance analytics and leaderboard functionality.

### 6. Human and Group Challenges
- Provides human challenger and group challenge interfaces.
- Allows participants to contribute arguments to a debate challenge.

## 🧠 How It Works

1. **Question Input:** A user enters a debate question.
2. **Agent Discussion:** Three LLM agents generate responses from different perspectives.
3. **Memory Masking:** The system displays information retained or discarded by agents.
4. **Debate Storage:** Debate rounds and agent responses are saved.
5. **Evidence Retrieval:** The RAG system retrieves relevant debate evidence when users ask follow-up questions.
6. **Explainable Answers:** Retrieved evidence is presented with question, round, and agent references.

## 🏗️ System Architecture

```text
                 User
                  |
          Streamlit Dashboard
                  |
       +----------+----------+
       |          |          |
   Live Debate  Voice     RAG Query
       |       Input          |
       |          |           |
       +----------+-----------+
                  |
          Multi-Agent System
                  |
       +----------+----------+
       |          |          |
   Strategist  Sceptic   Verifier
       |          |          |
       +----------+----------+
                  |
           Memory Masking
                  |
           Debate History
                  |
          JSON Storage
                  |
          Hybrid Retrieval
          /             \
       BM25          Semantic
          \             /
             Reranking
                  |
          Evidence + Citations
```

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| LLM Integration | LangChain |
| Hosted LLM API | Groq API |
| Retrieval | BM25, Semantic Search |
| Storage | JSON |
| Voice | Speech transcription |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
DebateGuard-AI/
│
├── dashboard/
│   ├── app.py
│   └── static/
│
├── debateguard/
│   ├── live/
│   │   └── ...
│   ├── rag/
│   │   └── ...
│   └── analytics.py
│
├── data/
│   └── ...
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: The project structure above is a high-level overview. Update it if your actual repository contains additional files or folders.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/prerona-sketch/DebateGuard-AI.git
cd DebateGuard-AI
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API credentials

Configure your Groq API key using the environment variable or secrets configuration expected by the application.

**Important:** Never upload API keys, `.env` files, or Streamlit secrets to GitHub.

### 5. Run the application

```bash
streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal to access the dashboard.

## 🎥 Demo

**Demo Video:**  
[Watch the DebateGuard-AI Demo](https://docs.google.com/videos/d/13rJ9iKTxSxsTlCz-R95dhM7wEqT8fKW9tABB2tCmi0k/play?usp=sharing)

**GitHub Repository:**  
https://github.com/prerona-sketch/DebateGuard-AI

**Live Application:**  
[Add your deployed application URL here]

## 🌟 Future Scope

- Improve memory-selection strategies across multiple debate rounds.
- Introduce more evaluation metrics for agent reasoning and consistency.
- Expand human-versus-AI debate capabilities.
- Improve retrieval accuracy and evidence-grounded explanations.
- Support additional LLM providers and deployment options.

## 👩‍💻 Team

**Project:** DebateGuard-AI  
**Hackathon:** Rack It Up 2026  
**Team Name:** [Add Team Name]  
**Team Leader:** [Add Team Leader]  
**Team Members:** [Add Member Names]

---

*Built for Rack It Up 2026 — making multi-agent AI debates more transparent, traceable, and explainable.*