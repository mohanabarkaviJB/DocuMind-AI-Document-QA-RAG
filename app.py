import streamlit as st
import chromadb
import html
import textwrap


from rag import ask_question
from document_manager import add_pdf_to_database


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. DATABASE CONNECTION
# ==================================================

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="document_collection"
)


# ==================================================
# 3. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "upload_notice" not in st.session_state:
    st.session_state.upload_notice = None


# ==================================================
# 4. CUSTOM CSS AND ANIMATIONS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #312e81 0%, transparent 35%),
        radial-gradient(circle at 90% 80%, #164e63 0%, transparent 35%),
        linear-gradient(135deg, #080d1d, #111827, #101b35);

    color: #f8fafc;
    background-size: 200% 200%;
    animation: backgroundMove 16s ease infinite;
}

@keyframes backgroundMove {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(18px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes glow {
    0%, 100% {
        box-shadow: 0 0 15px rgba(99,102,241,0.12);
    }
    50% {
        box-shadow: 0 0 28px rgba(99,102,241,0.35);
    }
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: rgba(9, 15, 33, 0.97);
    border-right: 1px solid rgba(148,163,184,0.15);
}

.hero {
    padding: 38px;
    border-radius: 24px;
    background: linear-gradient(
        120deg,
        rgba(79,70,229,0.30),
        rgba(14,165,233,0.13)
    );
    border: 1px solid rgba(165,180,252,0.25);
    animation: fadeIn 0.8s ease;
    margin-bottom: 25px;
}

.hero-label {
    color: #a5b4fc;
    font-weight: 700;
    letter-spacing: 1px;
    font-size: 13px;
}

.hero-title {
    font-size: 43px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #ffffff;
    margin-top: 12px;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 15px;
    line-height: 1.8;
    margin-top: 12px;
}

.feature-card {
    background: rgba(30,41,59,0.58);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 18px;
    padding: 22px;
    min-height: 145px;
    transition: all 0.3s ease;
    animation: fadeIn 0.9s ease;
}

.feature-card:hover {
    transform: translateY(-7px) scale(1.02);
    border-color: rgba(129,140,248,0.65);
    animation: glow 2s infinite;
}

.feature-icon {
    font-size: 28px;
    margin-bottom: 12px;
}

.feature-title {
    color: #e0e7ff;
    font-weight: 700;
    font-size: 16px;
}

.feature-description {
    color: #94a3b8;
    font-size: 12px;
    line-height: 1.7;
}

.status-card {
    background: rgba(30,41,59,0.7);
    border: 1px solid rgba(148,163,184,0.15);
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 10px;
}

.source-card {
    background: rgba(30,41,59,0.75);
    border: 1px solid rgba(129,140,248,0.25);
    border-radius: 12px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #cbd5e1;
    font-size: 13px;
    transition: 0.25s ease;
}

.source-card:hover {
    transform: translateX(5px);
    border-color: #818cf8;
}

div[data-testid="stChatMessage"] {
    background: rgba(30,41,59,0.48);
    border: 1px solid rgba(148,163,184,0.13);
    border-radius: 16px;
    padding: 14px;
    animation: fadeIn 0.35s ease;
}

.stButton button {
    border-radius: 10px;
    border: 1px solid rgba(129,140,248,0.4);
    background: linear-gradient(120deg,#4f46e5,#2563eb);
    color: white;
    font-weight: 600;
    transition: all 0.25s ease;
}

.stButton button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(79,70,229,0.35);
    border-color: #a5b4fc;
}

hr {
    border-color: rgba(148,163,184,0.18);
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 5. DOCUMENT FUNCTIONS
# ==================================================

def get_documents():

    data = collection.get(
        include=["metadatas"]
    )

    names = set()

    for metadata in data["metadatas"]:

        if metadata and metadata.get("source"):
            names.add(metadata["source"])

    return sorted(names)


def get_document_chunk_count(filename):

    data = collection.get(
        where={"source": filename},
        include=["metadatas"]
    )

    return len(data["ids"])


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#a5b4fc;'>✦ DocuMind AI</h2>",
        unsafe_allow_html=True
    )

    st.caption("Intelligent Document Assistant")

    st.divider()

    # PDF Upload

    st.markdown("### 📤 Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose your document",
        type=["pdf"]
    )

    if st.button(
        "⚡ Upload & Process",
        use_container_width=True
    ):

        if uploaded_file is None:

            st.warning("Please select a PDF first.")

        else:

            with st.spinner("Processing your document..."):

                try:

                    total_chunks = add_pdf_to_database(
                        uploaded_file.getvalue(),
                        uploaded_file.name
                    )

                    st.session_state.upload_notice = (
                        f"{uploaded_file.name} processed successfully. "
                        f"{total_chunks} chunks stored."
                    )

                    st.rerun()

                except Exception as error:

                    st.error(f"Upload failed: {error}")

    if st.session_state.upload_notice:

        st.success(st.session_state.upload_notice)

        if st.button("Dismiss message"):
            st.session_state.upload_notice = None
            st.rerun()

    st.divider()

    # Document Library

    st.markdown("### 📚 Document Library")

    document_names = get_documents()

    if document_names:

        selected_document = st.selectbox(
            "Select a document",
            document_names,
            key="selected_document"
        )

        selected_count = get_document_chunk_count(
            selected_document
        )

        st.caption(
            f"📄 {len(document_names)} documents available"
        )

        st.caption(
            f"🧩 {selected_count} chunks indexed"
        )

    else:

        selected_document = None

        st.info("Upload a PDF to get started.")

    st.divider()

    # Chat Settings

    st.markdown("### ⚙️ Chat Settings")

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.divider()

    # System Status

    st.markdown("### 🟢 System Status")

    st.markdown("""
    <div class="status-card">
        <div>🟢 Python Application</div>
        <div>🟢 ChromaDB Vector Store</div>
        <div>🟢 Ollama Local LLM</div>
        <div>🟢 Streamlit Interface</div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("DocuMind AI • RAG Application")


# ==================================================
# 7. HERO SECTION
# ==================================================

st.markdown("""
<div class="hero">
<div class="hero-label">
✦ AI POWERED DOCUMENT INTELLIGENCE
</div>

<div class="hero-title">
Ask Your Documents.
</div>

<div class="hero-subtitle">
Your personal AI research assistant.
Upload documents, retrieve relevant information,
and get context-aware answers using
Retrieval-Augmented Generation.
</div>
</div>
""", unsafe_allow_html=True)

# ==================================================
# 8. FEATURE CARDS
# ==================================================

col1, col2, col3 = st.columns(3)

features = [
    (
        "📄",
        "Smart Document Processing",
        "Extract and organize information from PDF documents."
    ),
    (
        "🔍",
        "Semantic Search",
        "Retrieve relevant document chunks using vector embeddings."
    ),
    (
        "🤖",
        "AI-Powered Answers",
        "Generate grounded answers using a local language model."
    )
]

for column, feature in zip(
    [col1, col2, col3],
    features
):

    with column:

        card_html = textwrap.dedent(f"""
        <div class="feature-card">
            <div class="feature-icon">{feature[0]}</div>
            <div class="feature-title">{feature[1]}</div>
            <div class="feature-description">
                {feature[2]}
            </div>
        </div>
        """).strip()

        st.markdown(
            card_html,
            unsafe_allow_html=True
        )


# ==================================================
# 9. DOCUMENT CHAT
# ==================================================

st.markdown("### 💬 Document Chat")

if selected_document:

    safe_name = html.escape(selected_document)

    document_html = textwrap.dedent(f"""
    <div class="status-card">
        <span style="color:#94a3b8;">CURRENT DOCUMENT</span>
        <div style="font-size:17px;font-weight:700;color:#c7d2fe;">
            📘 {safe_name}
        </div>
    </div>
    """).strip()

    st.markdown(
        document_html,
        unsafe_allow_html=True
    )

else:

    st.warning(
        "Please upload and select a PDF document before chatting."
    )


# ==================================================
# 10. DISPLAY CHAT HISTORY
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        sources = message.get("sources", [])

        if sources:

            st.markdown("**📚 Sources**")

            unique_sources = {
                (
                    source.get("source", "Unknown"),
                    source.get("page", "Unknown")
                )
                for source in sources
            }

            for source_name, page_number in sorted(
                unique_sources,
                key=lambda item: (
                    str(item[0]),
                    str(item[1])
                )
            ):

                st.markdown(
                    f"- 📄 **{source_name}** | Page: {page_number}"
                )


# ==================================================
# 11. CHAT INPUT AND AI RESPONSE
# ==================================================

question = st.chat_input(
    "Ask anything about your selected document..."
)

if question:

    if not selected_document:

        st.warning("Please select a PDF document first.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "🔍 Retrieving information and generating answer..."
            ):

                try:

                    answer, sources = ask_question(
                        question,
                        selected_document
                    )

                    st.markdown(answer)

                    if sources:

                        st.markdown("**📚 Sources**")

                        unique_sources = {
                            (
                                source.get("source", "Unknown"),
                                source.get("page", "Unknown")
                            )
                            for source in sources
                        }

                        for source_name, page_number in sorted(
                            unique_sources,
                            key=lambda item: (
                                str(item[0]),
                                str(item[1])
                            )
                        ):

                            st.markdown(
                                f"- 📄 **{source_name}** | Page: {page_number}"
                            )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    error_message = f"Something went wrong: {error}"

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    })


# ==================================================
# 12. DOWNLOAD CHAT HISTORY
# ==================================================

if st.session_state.messages:

    st.divider()

    st.markdown("### 📥 Export Conversation")

    transcript = []

    for message in st.session_state.messages:

        role = message["role"].upper()

        transcript.append(
            f"{role}:\n{message['content']}\n"
        )

        for source in message.get("sources", []):

            transcript.append(
                f"Source: {source.get('source', 'Unknown')} "
                f"| Page: {source.get('page', 'Unknown')}\n"
            )

    chat_text = "\n".join(transcript)

    st.download_button(
        label="⬇️ Download Chat History",
        data=chat_text,
        file_name="DocuMind_AI_Chat.txt",
        mime="text/plain"
    )


# ==================================================
# 13. FOOTER
# ==================================================

st.markdown("""
<hr>

<div style="
    text-align:center;
    color:#64748b;
    font-size:12px;
    padding:15px;
">
    ✦ DocuMind AI | Retrieval-Augmented Generation
    <br>
    Built with Python • Streamlit • ChromaDB • Ollama
</div>
""", unsafe_allow_html=True)