import streamlit as st
from rag_chain import build_rag_chain, query_stream, get_vectorstore_stats, OLLAMA_MODEL

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediQuery",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — calming clinical palette ────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,500;8..60,600&display=swap');

    :root {
        --bg:            #F4F6F3;
        --bg-card:       #FFFFFF;
        --bg-user-bubble:#E3EFEC;
        --text:          #26312E;
        --text-dim:      #7C8F8A;
        --accent:        #3E8E7E;
        --accent-2:      #E28B6D;
        --accent-soft:   rgba(62, 142, 126, 0.12);
        --accent-2-soft: rgba(226, 139, 109, 0.14);
        --border:        #E1E8E3;
    }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background:
            radial-gradient(700px circle at 10% -10%, rgba(62,142,126,0.10), transparent 55%),
            radial-gradient(600px circle at 95% 5%, rgba(226,139,109,0.10), transparent 50%),
            var(--bg);
        color: var(--text);
    }

    #MainMenu, footer { visibility: hidden; }

    /* Streamlit's native top toolbar (the "Deploy" bar) */
    header[data-testid="stHeader"] {
        background: var(--bg) !important;
    }

    /* Bottom fixed container that wraps the chat input */
    [data-testid="stBottom"],
    [data-testid="stBottomBlockContainer"] {
        background: var(--bg) !important;
    }
    [data-testid="stChatInput"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 16px !important;
    }
    [data-testid="stChatInput"] textarea {
        background: var(--bg-card) !important;
        color: var(--text) !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--text-dim) !important;
    }

    /* ── Top bar ──────────────────────────────────────────────────────────── */
    .topbar {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 6px 2px 18px 2px;
        border-bottom: 1px solid var(--border);
        margin-bottom: 6px;
    }
    .topbar .mark {
        width: 30px; height: 30px;
        border-radius: 8px;
        background: linear-gradient(135deg, var(--accent), var(--accent-2));
        color: white;
        display: flex; align-items: center; justify-content: center;
        font-size: 16px;
    }
    .topbar .name { font-size: 1.05rem; font-weight: 600; color: var(--text); }
    .topbar .stats { margin-left: auto; font-size: 12px; color: var(--text-dim); }

    /* ── Home screen (no messages yet) ───────────────────────────────────── */
    .home-greeting {
        font-family: 'Source Serif 4', serif;
        font-size: 2.2rem;
        font-weight: 500;
        text-align: center;
        margin: 48px 0 6px 0;
        background: linear-gradient(100deg, var(--accent) 10%, var(--accent-2) 90%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .home-sub {
        text-align: center;
        color: var(--text-dim);
        font-size: 0.95rem;
        margin-bottom: 30px;
    }

    .card-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 30px; height: 30px;
        border-radius: 9px;
        font-size: 15px;
        margin-bottom: 8px;
    }
    .card-icon.teal  { background: var(--accent-soft); }
    .card-icon.coral { background: var(--accent-2-soft); }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 18px !important;
        box-shadow: 0 2px 10px rgba(38, 49, 46, 0.05) !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] .stButton button,
    div[data-testid="stVerticalBlockBorderWrapper"] button[kind="secondary"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 16px !important;
        color: var(--text) !important;
        font-size: 13.5px !important;
        text-align: left !important;
        padding: 16px 18px !important;
        min-height: 82px !important;
        white-space: normal !important;
        transition: 0.15s ease !important;
        box-shadow: none !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] .stButton button:hover,
    div[data-testid="stVerticalBlockBorderWrapper"] button[kind="secondary"]:hover {
        border-color: var(--accent) !important;
        background: var(--accent-soft) !important;
        color: var(--text) !important;
    }

    /* Global button fallback so nothing renders in raw dark-mode defaults */
    .stButton button, button[kind="secondary"], button[kind="primary"] {
        background: var(--bg-card) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        box-shadow: none !important;
    }

    /* ── Chat messages ────────────────────────────────────────────────────── */
    [data-testid="stChatMessage"] { background: transparent; padding: 10px 0; }

    [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessageContent"] li {
        font-family: 'Source Serif 4', serif;
        font-size: 16px;
        line-height: 1.65;
        color: var(--text);
    }

    /* Source cards */
    .source-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        border-radius: 10px;
        padding: 10px 14px;
        margin-top: 8px;
    }
    .source-card .src-title {
        font-family: 'Inter', sans-serif;
        font-size: 12px;
        font-weight: 600;
        color: var(--accent);
        margin-bottom: 4px;
    }
    .source-card .src-snippet {
        font-family: 'Inter', sans-serif;
        font-size: 12.5px;
        color: var(--text-dim);
        line-height: 1.5;
    }

    .disclaimer {
        text-align: center;
        color: var(--text-dim);
        font-size: 11.5px;
        margin-top: 10px;
    }

    /* ── Sidebar ──────────────────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: #ECF2F0;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] * {
        color: var(--text) !important;
    }
    section[data-testid="stSidebar"] .sidebar-heading {
        color: var(--text-dim) !important;
    }
    section[data-testid="stSidebar"] .stButton button {
        width: 100%;
        border-radius: 10px;
        font-size: 13.5px;
    }
    .new-chat-btn button {
        background: linear-gradient(135deg, var(--accent), var(--accent-2)) !important;
        color: white !important;
        border: none !important;
        font-weight: 600 !important;
    }
    .sidebar-heading {
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin: 18px 0 8px 0;
    }
    .history-item button {
        background: transparent !important;
        border: 1px solid transparent !important;
        text-align: left !important;
        font-size: 13px !important;
        padding: 6px 10px !important;
    }
    .history-item button:hover {
        background: var(--accent-soft) !important;
        border: 1px solid var(--border) !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Load RAG chain (cached so it only loads once) ────────────────────────────
@st.cache_resource(show_spinner="Loading MediQuery...")
def load_chain():
    return build_rag_chain()

@st.cache_resource(show_spinner=False)
def load_stats():
    return get_vectorstore_stats()

chain, retriever = load_chain()
stats = load_stats()

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "conversations" not in st.session_state:
    st.session_state.conversations = []   # archived past chats: [{"id", "title", "messages"}]
if "next_conv_id" not in st.session_state:
    st.session_state.next_conv_id = 1


def _make_title(messages):
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "Untitled chat")
    return (first_user[:42] + "…") if len(first_user) > 42 else first_user


def archive_current_chat():
    """Move the currently open conversation into history, if it has content."""
    if st.session_state.messages:
        st.session_state.conversations.insert(0, {
            "id": st.session_state.next_conv_id,
            "title": _make_title(st.session_state.messages),
            "messages": st.session_state.messages,
        })
        st.session_state.next_conv_id += 1
        st.session_state.messages = []

# ── Top bar ──────────────────────────────────────────────────────────────────
chunk_label = stats["chunk_count"] if stats["chunk_count"] is not None else "—"
doc_label = stats["document_count"] or 0
st.markdown(f"""
<div class="topbar">
    <div class="mark">🩺</div>
    <div class="name">MediQuery</div>
    <div class="stats">{doc_label} doc(s) · {chunk_label} chunks · {OLLAMA_MODEL} (local)</div>
</div>
""", unsafe_allow_html=True)


import re


def format_for_markdown(text: str) -> str:
    """
    Local models often emit bullets like "• item • item • item" all on one
    line, which Streamlit's markdown renderer shows as one run-on paragraph
    instead of a list. Force every bullet / numbered item onto its own line
    and normalize "•" to a proper markdown "-" so it always renders as a
    real list regardless of what the model actually produced.
    """
    if not text:
        return text
    # Break before any bullet character that isn't already at the start of a line
    text = re.sub(r'[ \t]*•[ \t]*', '\n- ', text)
    # Also catch "- " bullets the model already used but glued together mid-line
    text = re.sub(r'(?<!\n)(?<!^)[ \t]+-\s(?=[A-Z0-9])', '\n- ', text)
    # Break before inline numbered list items like " 2. Something"
    text = re.sub(r'(?<!\n)(?<!^)[ \t]+(\d+)\.\s(?=[A-Z])', r'\n\1. ', text)
    # Collapse any accidental triple+ newlines from the substitutions above
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def render_sources(sources):
    with st.expander(f"📄 {len(sources)} source passage(s)"):
        for s in sources:
            page_display = int(s["page"]) + 1 if str(s["page"]).isdigit() else s["page"]
            st.markdown(
                f"""<div class="source-card">
                    <div class="src-title">{s['source']} — page {page_display}</div>
                    <div class="src-snippet">{s['snippet']}</div>
                </div>""",
                unsafe_allow_html=True,
            )


def render_copy_box(answer: str):
    with st.expander("📋 Copy answer as text"):
        st.code(answer, language=None)


def run_query(question: str):
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant", avatar="🩺"):
        with st.spinner("Reading your documents..."):
            token_gen, sources = query_stream(chain, retriever, question)
        stream_slot = st.empty()
        with stream_slot:
            raw_answer = st.write_stream(token_gen)
        answer = format_for_markdown(raw_answer)
        if answer != raw_answer:
            stream_slot.markdown(answer)  # re-render with proper line breaks
        render_sources(sources)
        render_copy_box(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })


SAMPLE_QUESTIONS = [
    ("🌡️", "teal",  "What are the symptoms of hypertension?"),
    ("🎯", "coral", "What is the recommended blood pressure target?"),
    ("🥗", "coral", "What lifestyle changes help with high blood pressure?"),
    ("🔍", "teal",  "How is hypertension diagnosed?"),
]

# ── Home screen vs. chat view ─────────────────────────────────────────────────
has_conversation = bool(st.session_state.messages) or st.session_state.pending_question

if not has_conversation:
    st.markdown('<div class="home-greeting">Ready when you are.</div>', unsafe_allow_html=True)
    st.markdown('<div class="home-sub">Ask a question grounded in your indexed medical documents</div>', unsafe_allow_html=True)

    cols = st.columns(2)
    for i, (icon, tone, q) in enumerate(SAMPLE_QUESTIONS):
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f'<div class="card-icon {tone}">{icon}</div>', unsafe_allow_html=True)
                if st.button(q, key=f"sample_{i}", use_container_width=True):
                    st.session_state.pending_question = q
                    st.rerun()
else:
    for msg in st.session_state.messages:
        avatar = "🧑" if msg["role"] == "user" else "🩺"
        with st.chat_message(msg["role"], avatar=avatar):
            content = format_for_markdown(msg["content"]) if msg["role"] == "assistant" else msg["content"]
            st.markdown(content)
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])
                render_copy_box(content)

    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        last_question = next(
            (m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"),
            None,
        )
        if last_question and st.button("🔄 Regenerate response", key="regen"):
            st.session_state.messages = st.session_state.messages[:-2]
            st.session_state.pending_question = last_question
            st.rerun()

# ── Handle a question clicked as a suggestion / regenerate ───────────────────
if st.session_state.pending_question:
    q = st.session_state.pending_question
    st.session_state.pending_question = None
    run_query(q)

# ── Chat input ────────────────────────────────────────────────────────────────
if question := st.chat_input("Ask a medical question..."):
    run_query(question)

st.markdown(
    '<div class="disclaimer">MediQuery can make mistakes. Check important medical information.</div>',
    unsafe_allow_html=True,
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="new-chat-btn">', unsafe_allow_html=True)
    if st.button("＋ New chat", use_container_width=True):
        archive_current_chat()
        st.session_state.pending_question = None
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.conversations:
        st.markdown('<div class="sidebar-heading">History</div>', unsafe_allow_html=True)
        for conv in st.session_state.conversations:
            row = st.columns([5, 1])
            with row[0]:
                st.markdown('<div class="history-item">', unsafe_allow_html=True)
                if st.button(conv["title"], key=f"hist_{conv['id']}", use_container_width=True):
                    archive_current_chat()  # save whatever's open now before switching away
                    st.session_state.conversations = [
                        c for c in st.session_state.conversations if c["id"] != conv["id"]
                    ]
                    st.session_state.messages = conv["messages"]
                    st.session_state.pending_question = None
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
            with row[1]:
                if st.button("✕", key=f"del_{conv['id']}", help="Delete this chat"):
                    st.session_state.conversations = [
                        c for c in st.session_state.conversations if c["id"] != conv["id"]
                    ]
                    st.rerun()

        if st.button("🗑️ Clear all history", use_container_width=True, key="clear_all_history"):
            st.session_state.conversations = []
            st.rerun()

    st.markdown('<div class="sidebar-heading">About</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        MediQuery uses Retrieval-Augmented Generation to answer medical
        questions grounded in the reference PDFs you've indexed, with every
        answer traceable back to a source passage.

        - 🦙 LLM: {OLLAMA_MODEL} (via local Ollama)
        - 🧠 Embeddings: MiniLM-L6-v2
        - 🗄️ Vector DB: ChromaDB
        - 🔒 100% offline, no API costs
        """
    )