import time
import streamlit as st
from adoptive_rag_system import adaptive_rag

# -----------------------------------------
# Page Configuration
# -----------------------------------------
st.set_page_config(
    page_title="Adaptive RAG HR Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------
# Custom CSS for Interview-Ready UI
# -----------------------------------------
st.markdown(
    """
    <style>
    /* Main background & typography */
    .stApp {
        background: radial-gradient(circle at top right, #1e293b 0%, #0f172a 55%, #090d16 100%);
        color: #f1f5f9;
    }

    /* Ensure all markdown text is crisp and readable */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #f1f5f9 !important;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0b1120 !important;
        border-right: 1px solid rgba(148, 163, 184, 0.15);
    }

    /* Chat message cards */
    div[data-testid="stChatMessage"] {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        backdrop-filter: blur(8px);
    }

    /* Header banner */
    .hero-banner {
        background: linear-gradient(120deg, rgba(56, 189, 248, 0.14) 0%, rgba(139, 92, 246, 0.14) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.25rem;
        backdrop-filter: blur(10px);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38bdf8, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 0.95rem;
        margin-top: 0.4rem;
    }

    /* Route & latency badges */
    .badge-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-bottom: 0.6rem;
    }
    .badge-pinecone {
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.45);
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-web {
        display: inline-block;
        background: rgba(245, 158, 11, 0.18);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.45);
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-time {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 500;
    }

    /* Sidebar cards */
    .sidebar-card {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------
# Session State Initialization
# -----------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# -----------------------------------------
# Sidebar: Architecture & Demo Controls
# -----------------------------------------
with st.sidebar:
    st.markdown("### 🧠 Adaptive RAG Architecture")
    st.markdown(
        """
        <div class="sidebar-card">
            <small style="color:#94a3b8;">
            <b>LangGraph Pipeline:</b><br/>
            1. <b>Enhance Query</b> (Ollama Llama 3.2)<br/>
            2. <b>Retrieve Context</b> (Pinecone Vector DB)<br/>
            3. <b>Validate Relevance</b> (GPT-4o-mini)<br/>
            4. <b>Conditional Route:</b><br/>
               &nbsp;&nbsp;• ✅ Relevant → <i>Generate from HR Docs</i><br/>
               &nbsp;&nbsp;• 🌐 Irrelevant → <i>Tavily Web Search</i> → <i>Generate</i>
            </small>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 💡 Demo Questions")
    st.caption("Click a question to test either the HR Knowledge Base or Web Search fallback:")

    sample_questions = [
        "What is the company PTO and leave policy?",
        "How does the employee onboarding process work?",
        "What are the latest 2026 remote work labor laws?",
        "What is the current weather in Colombo?",
    ]

    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state.pending_prompt = q

    st.divider()

    st.markdown("### ⚙️ Stack")
    st.markdown(
        """
        - **Orchestration:** LangGraph
        - **Primary LLM:** `gpt-4o-mini`
        - **Query Enhancer:** `llama3.2:latest` (Ollama)
        - **Vector DB:** Pinecone (`hrdocumentsv3`)
        - **Web Fallback:** Tavily Search
        """
    )

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

# -----------------------------------------
# Main Hero Banner
# -----------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Adaptive RAG HR Assistant</div>
        <div class="hero-subtitle">
            Intelligent dual-path retrieval powered by <b>LangGraph</b>, <b>Pinecone</b>, <b>Ollama</b>, and <b>Tavily Web Search</b>.
            Automatically validates document relevance and falls back to live web search when needed.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------
# Render Chat History
# -----------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            elapsed = meta.get("elapsed", None)
            time_badge = f'<span class="badge-time">⏱️ {elapsed:.2f}s</span>' if elapsed is not None else ""
            if meta.get("is_relevant"):
                st.markdown(f'<div class="badge-row"><span class="badge-pinecone">📚 Source: Pinecone HR Knowledge Base</span>{time_badge}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="badge-row"><span class="badge-web">🌐 Source: Tavily Live Web Search</span>{time_badge}</div>', unsafe_allow_html=True)

        st.markdown(msg["content"])

        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            with st.expander("🔍 Pipeline Trace & Retrieved Evidence"):
                st.markdown(f"**Enhanced Query:** `{meta.get('enriched_question', 'N/A')}`")
                st.markdown(f"**Context Relevant:** `{meta.get('is_relevant', False)}`")
                if meta.get("is_relevant"):
                    st.text_area("Retrieved Pinecone Context", meta.get("context", ""), height=180, disabled=True)
                else:
                    st.text_area("Tavily Web Search Results", meta.get("web_result", ""), height=180, disabled=True)

# -----------------------------------------
# Handle User Input (Chat Input or Demo Button)
# -----------------------------------------
user_prompt = st.chat_input("Ask an HR policy question or anything else...")

if st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_prompt:
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Run Adaptive RAG with live node-by-node streaming
    with st.chat_message("assistant"):
        initial_state = {
            "question": user_prompt,
            "context": "",
            "is_relevant": False,
            "answer": "",
            "enriched_question": "",
            "web_result": "",
        }

        final_state = dict(initial_state)
        start_time = time.time()

        with st.status("🚀 Running Adaptive RAG Pipeline...", expanded=True) as status:
            try:
                for event in adaptive_rag.stream(initial_state):
                    for node_name, node_output in event.items():
                        final_state.update(node_output)

                        if node_name == "enhance_query":
                            st.write(f"✨ **Query Enhanced:** `{node_output.get('enriched_question', '')}`")
                        elif node_name == "retrieve_context":
                            st.write("📚 **Pinecone Retrieval:** Fetched top matching HR document chunks.")
                        elif node_name == "validate_context":
                            relevant = node_output.get("is_relevant", False)
                            if relevant:
                                st.write("✅ **Relevance Check:** Context is relevant! Routing to HR Knowledge Base.")
                            else:
                                st.write("⚠️ **Relevance Check:** Context insufficient. Switching to Tavily Web Search...")
                        elif node_name == "web_search_node":
                            st.write("🌐 **Web Search:** Retrieved live results from Tavily.")
                        elif node_name in ("generate_from_context", "generate_from_web"):
                            st.write("🤖 **Answer Generated:** Synthesizing final response.")

                status.update(label="✅ Pipeline Complete", state="complete", expanded=False)

            except Exception as e:
                status.update(label="❌ Pipeline Error", state="error", expanded=True)
                st.error(f"An error occurred while running the pipeline: {e}")
                st.stop()

        elapsed = time.time() - start_time
        time_badge = f'<span class="badge-time">⏱️ {elapsed:.2f}s</span>'

        # Render route badge
        if final_state.get("is_relevant"):
            st.markdown(f'<div class="badge-row"><span class="badge-pinecone">📚 Source: Pinecone HR Knowledge Base</span>{time_badge}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="badge-row"><span class="badge-web">🌐 Source: Tavily Live Web Search</span>{time_badge}</div>', unsafe_allow_html=True)

        # Render final answer
        answer = final_state.get("answer", "No answer generated.")
        st.markdown(answer)

        # Render inspector
        with st.expander("🔍 Pipeline Trace & Retrieved Evidence"):
            st.markdown(f"**Enhanced Query:** `{final_state.get('enriched_question', 'N/A')}`")
            st.markdown(f"**Context Relevant:** `{final_state.get('is_relevant', False)}`")
            if final_state.get("is_relevant"):
                st.text_area("Retrieved Pinecone Context", final_state.get("context", ""), height=180, disabled=True)
            else:
                st.text_area("Tavily Web Search Results", final_state.get("web_result", ""), height=180, disabled=True)

        # Save to history
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "meta": {
                    "is_relevant": final_state.get("is_relevant", False),
                    "enriched_question": final_state.get("enriched_question", ""),
                    "context": final_state.get("context", ""),
                    "web_result": final_state.get("web_result", ""),
                    "elapsed": elapsed,
                },
            }
        )
