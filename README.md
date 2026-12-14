# 🧠 Adaptive RAG — Self-Correcting LangGraph Retrieval System

## Stateful Query Routing, Document Grading, Hallucination Evaluation & Query Rewriting

An advanced self-correcting Retrieval-Augmented Generation (RAG) system built with LangGraph, LangChain, and Streamlit that dynamically routes queries, grades retrieved document relevance, rewrites suboptimal queries, and verifies generated answers against hallucinations.

The system combines:

- Stateful cyclic LangGraph self-correcting RAG engine (`adoptive_rag_system.py`)
- Multi-chain LangChain orchestration & aggregation pipelines (`langchainAgregeator.py`, `langchain-quickstart.py`)
- Interactive Adaptive RAG testing & visualization UI built with Streamlit (`app.py`, `main.py`)

---

# 📌 Project Overview

Standard linear RAG pipelines frequently fail on complex or ambiguous questions due to:

- Retrieving irrelevant or noisy document chunks (`hrdocument.pdf`) without quality checks
- Generating hallucinated answers when retrieved context does not support the claim
- Failing to reformulate poorly phrased user queries when initial retrieval falls short
- Treating simple direct questions and deep document-specific queries identically

This system replaces rigid linear retrieval with an intelligent, self-correcting LangGraph state machine that evaluates and refines every step before returning a final response.

The adaptive intelligence is generated using:

- LangGraph conditional routing & self-reflection nodes (`adoptive_rag_system.py`)
- Document relevance grading & automatic query rewriting loops
- Hallucination & answer-usefulness evaluation gates
- Interactive Streamlit interface (`app.py`) backed by indexed knowledge (`hrdocument.pdf`)

---

# 🎯 Project Objectives

The objectives of this system are:

- Build a self-correcting Adaptive RAG architecture using LangGraph cyclic workflows
- Dynamically route incoming queries between vectorstore retrieval and direct LLM reasoning
- Filter out irrelevant chunks via automated document relevance grading
- Iteratively rewrite queries when initial retrieval does not yield useful context
- Enforce strict hallucination and answer-groundedness checks prior to output

---

# 🧠 AI & Graph Architecture

## Core Self-Correcting RAG Engine

### LangGraph + LangChain Conditional State Machine

The system uses a cyclic LangGraph architecture (`adoptive_rag_system.py`) because:

- Enables conditional branching based on query intent and retrieval quality
- Evaluates retrieved chunks from `hrdocument.pdf` before generation
- Loops back to rewrite ambiguous queries instead of forcing poor answers
- Validates final responses against source documents to eliminate hallucinations

---

# 🔍 Adaptive RAG Pipeline & Evaluation Gates

The platform processes user queries across intelligent self-correcting stages.

## Query Analysis & Dynamic Routing

Includes:

- Intent classification (Document Knowledge Base vs. General Reasoning)
- Vectorstore retrieval trigger for domain-specific questions (`hrdocument.pdf`)
- Direct synthesis path when external document lookup is unnecessary

---

## Document Relevance Grading & Query Rewriting

Retrieved document chunks undergo automated quality filtering:

- Binary/scored relevance grading for each retrieved chunk
- Discarding off-topic passages before LLM context injection
- Automatic query transformation/rewriting loop if relevant documents are insufficient

---

## Hallucination & Groundedness Verification

Generated answers pass through post-generation quality gates:

- **Groundedness Check:** Verifies that the response is fully supported by retrieved facts
- **Answer Utility Check:** Confirms the generated output directly addresses the user's question
- Automatic regeneration or query refinement if hallucination is detected

---

# 🏗 System Architecture

```text
User Query
 ↓
Streamlit Adaptive RAG Interface (app.py)
 ↓
LangGraph State Machine (adoptive_rag_system.py)
 ↓
Query Router (Vectorstore vs. Direct LLM)
 ↓
Document Retrieval (hrdocument.pdf) → Relevance Grader
   ├── [Not Relevant] → Query Rewriter ↺ (Retry Retrieval)
   └── [Relevant]     → Context-Grounded Answer Generation
                           ↓
                    Hallucination & Utility Grader
                           ├── [Grounded & Useful] → Final Verified Response
                           └── [Unsupported]       ↺ (Regenerate / Refine)
```

---

# 🖥 User Interface (Streamlit)

The frontend application was developed using:

## Streamlit

The UI allows users to test complex questions and observe how the Adaptive RAG system retrieves, grades, and verifies answers.

Users can:

- Submit domain-specific questions grounded in `hrdocument.pdf` or general queries
- Observe retrieval, grading, and self-correction behavior
- Inspect grounded, hallucination-checked responses in a clean interface
- Experiment with LangChain orchestration workflows

---

# ✨ UI Features

## Query & Knowledge Control Panel

The user can interact with:

- Natural-language question input
- Document knowledge base (`hrdocument.pdf`) query execution
- Execution status and workflow insights

---

## Self-Correcting RAG Process

The application:

1. Receives user query in Streamlit (`app.py`)
2. Initializes the LangGraph state workflow (`adoptive_rag_system.py`)
3. Routes the query and retrieves candidate passages from `hrdocument.pdf`
4. Grades document relevance and rewrites the query if needed
5. Generates an answer and validates it against hallucinations
6. Displays the verified response in the UI

---

## Output

The application displays:

- Grounded, hallucination-checked answer
- Clear policy/document-backed explanations
- Reliable responses even on ambiguously phrased queries

---

# 🛠 Technology Stack

## Programming

- Python

## Agentic RAG & Graph Orchestration

- LangGraph (`adoptive_rag_system.py`)
- LangChain (`langchainAgregeator.py`, `langchain-quickstart.py`)

## Vector Retrieval & Document Processing

- Document Embeddings & Vector Store
- Source Knowledge Document (`hrdocument.pdf`)

## Frontend & Application Entry

- Streamlit (`app.py`)
- Application Runner (`main.py`)

## Development Tools

- Visual Studio Code
- Git

---

# 📂 Project Structure

```text
Adaptive-RAG-LangGraph/
│
├── .streamlit/
│     Streamlit configuration & theme settings
│
├── adoptive_rag_system.py
│     Core LangGraph self-correcting Adaptive RAG state graph & graders
│
├── app.py
│     Streamlit interactive Adaptive RAG user interface
│
├── main.py
│     Application entry point & runner
│
├── langchainAgregeator.py
│     LangChain chain aggregation & orchestration utilities
│
├── langchain-quickstart.py
│     Modular LangChain prompt & LLM quickstart setup
│
├── hrdocument.pdf
│     Knowledge base document indexed for retrieval
│
├── requirements.txt
│     Project dependencies
│
├── .gitignore
│     Git ignore rules
│
└── README.md
```

---

# ⚙ Installation

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Configure environment variables

Set your LLM API key in a `.env` file or system environment:

```env
OPENAI_API_KEY=your_api_key_here
```

---

# ▶ Run Application

## Start the Streamlit Adaptive RAG UI

```bash
streamlit run app.py
```

*(Or execute via `python main.py` depending on your preferred entry point.)*

The application will open in your browser.

---

# 🔄 System Workflow

```text
User Question
      ↓
LangGraph Query Router
      ↓
Vector Retrieval (hrdocument.pdf)
      ↓
Document Relevance Grader ──(Irrelevant)──► Query Rewriter ──┐
      │ (Relevant)                                           │
      ▼                                                      │
LLM Answer Generator ◄───────────────────────────────────────┘
      ↓
Hallucination & Utility Check
      ↓
Final Verified Response
```

---

# 📊 System Evaluation

The Adaptive RAG system is evaluated using:

## Hallucination Resistance

Verifies that the hallucination grader catches unsupported claims before presenting answers.

---

## Retrieval Precision After Rewrite

Measures improvement in document relevance following automatic query rewriting loops.

---

## Answer Groundedness & Utility

Confirms final outputs accurately answer user intent based strictly on `hrdocument.pdf`.

---

# 🌐 Repository Visibility

This is a **Public Repository**.

The source code, LangGraph self-correcting state machine, LangChain modules, sample document, and Streamlit UI are open for portfolio review and demonstration.

---

# 🚀 Future Improvements

Future upgrades:

- Visual LangGraph node execution trace viewer inside the Streamlit sidebar
- Hybrid retrieval combining dense vector embeddings with BM25 keyword search
- Tavily web-search fallback node when local documents lack answer coverage
- Custom PDF upload directly through the Streamlit UI
- Automated RAGAS evaluation metrics (Faithfulness, Context Recall, Answer Relevance)
- Cloud deployment with Docker

---

# 👨‍💻 Developed By

 LangGraph + LangChain + Adaptive RAG + Streamlit Application Built ❤️ by <a href="https://github.com/IleeshaUdari"><strong>M.G.Ileesha Udari Sasmitha</strong></a>
````[cite: 14]
