"""
Universal Study Buddy - Main Frontend Application
🖥️ Streamlit UI for RAG Application
Yahan sirf UI aur user interaction hoga, logic src folder mein hai.
"""

import os
import logging
import streamlit as st
from datetime import datetime

from src.config import validate_azure_config
from src.loaders import UniversalLoader
from src.vector_store import VectorStoreManager
from src.rag_engine import RAGEngine


# ============================================================================
# LOGGING SETUP
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="🎓 Universal Study Buddy",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎓 Universal Study Buddy")
st.markdown("**Production-Grade RAG** | LangChain v1.0 | Azure OpenAI | Chroma DB")
st.divider()


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if "vector_store_manager" not in st.session_state:
    st.session_state.vector_store_manager = VectorStoreManager()

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "loaded_sources" not in st.session_state:
    st.session_state.loaded_sources = []

if "vectorstore_ready" not in st.session_state:
    st.session_state.vectorstore_ready = False


# ============================================================================
# SIDEBAR: CONFIGURATION & CONTENT LOADING
# ============================================================================

with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Azure Config Status
    is_valid, config_msg = validate_azure_config()
    if is_valid:
        st.success(config_msg)
    else:
        st.error(f"❌ {config_msg}")
        st.info("📌 Set these env variables: `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_VERSION`, `AZURE_DEPLOYMENT_NAME`, `AZURE_EMBEDDING_DEPLOYMENT_NAME`")

    # Check embeddings & LLM
    embeddings_ok = st.session_state.vector_store_manager.embeddings is not None
    llm_ok = st.session_state.rag_engine.llm is not None

    if embeddings_ok and llm_ok:
        st.success("✅ Embeddings & LLM Ready")
    elif not is_valid:
        st.warning("⏳ Configure Azure first")
    else:
        if not embeddings_ok:
            st.warning("⚠️ Embeddings initialization failed")
        if not llm_ok:
            st.warning("⚠️ LLM initialization failed")

    st.divider()
    st.header("📥 Load Content")

    # Source type selection
    source_type = st.radio(
        "Select source type:",
        options=["🎥 YouTube", "📄 PDF File", "🌐 Web URL"],
        horizontal=False,
    )

    # ====== YOUTUBE LOADER ======
    if "YouTube" in source_type:
        st.subheader("YouTube Video")
        youtube_url = st.text_input(
            "YouTube URL:",
            placeholder="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            key="yt_url_input",
        )
        
        if st.button("Load YouTube", type="primary", use_container_width=True):
            if not youtube_url.strip():
                st.error("❌ Please enter a YouTube URL")
            elif not (embeddings_ok and llm_ok):
                st.error("❌ Azure OpenAI not ready. Check configuration.")
            else:
                with st.spinner("🔄 Loading YouTube transcript..."):
                    docs, error = UniversalLoader.load_youtube(youtube_url)
                    
                    if error:
                        st.error(f"❌ {error}")
                    elif docs:
                        # Add to vector store
                        success = st.session_state.vector_store_manager.create_vectorstore(
                            docs,
                            collection_name=f"youtube_{len(st.session_state.loaded_sources)}"
                        )
                        
                        if success:
                            st.session_state.vectorstore_ready = True
                            source_name = docs[0].metadata.get("title", "YouTube Video")
                            st.session_state.loaded_sources.append(f"🎥 {source_name}")
                            st.success(f"✅ Loaded {len(docs)} chunks from YouTube")
                            st.rerun()
                        else:
                            st.error("❌ Failed to index content")

    # ====== PDF LOADER ======
    elif "PDF" in source_type:
        st.subheader("PDF Upload")
        uploaded_file = st.file_uploader(
            "Upload PDF file:",
            type=["pdf"],
            key="pdf_uploader",
        )
        
        temp_path = "temp_pdf.pdf"
        
        if uploaded_file and st.button("Load PDF", type="primary", use_container_width=True):
            if not (embeddings_ok and llm_ok):
                st.error("❌ Azure OpenAI not ready. Check configuration.")
            else:
                with st.spinner("🔄 Loading PDF..."):
                    # Save temp file
                    temp_path = "uploaded_file.name"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Load PDF
                    docs, error = UniversalLoader.load_pdf(temp_path)
                    
                    if error:
                        st.error(f"❌ {error}")
                    elif docs:
                        success = st.session_state.vector_store_manager.create_vectorstore(
                            docs,
                            collection_name=f"pdf_{len(st.session_state.loaded_sources)}"
                        )
                        
                        if success:
                            st.session_state.vectorstore_ready = True
                            st.session_state.loaded_sources.append(f"📄 {uploaded_file.name}")
                            st.success(f"✅ Loaded {len(docs)} pages from PDF")
                            st.rerun()
                        else:
                            st.error("❌ Failed to index content")

    # ====== WEB LOADER ======
    else:  # Web URL
        st.subheader("Web Page")
        web_url = st.text_input(
            "Web URL:",
            placeholder="https://example.com/article",
            key="web_url_input",
        )
        
        if st.button("Load Web", type="primary", use_container_width=True):
            if not web_url.strip():
                st.error("❌ Please enter a valid URL")
            elif not (embeddings_ok and llm_ok):
                st.error("❌ Azure OpenAI not ready. Check configuration.")
            else:
                with st.spinner("🔄 Loading web page..."):
                    docs, error = UniversalLoader.load_web(web_url)
                    
                    if error:
                        st.error(f"❌ {error}")
                    elif docs:
                        success = st.session_state.vector_store_manager.create_vectorstore(
                            docs,
                            collection_name=f"web_{len(st.session_state.loaded_sources)}"
                        )
                        
                        if success:
                            st.session_state.vectorstore_ready = True
                            st.session_state.loaded_sources.append(f"🌐 {web_url}")
                            st.success(f"✅ Loaded {len(docs)} chunks from web")
                            st.rerun()
                        else:
                            st.error("❌ Failed to index content")

    st.divider()
    st.header("📚 Loaded Sources")
    
    if st.session_state.loaded_sources:
        for source in st.session_state.loaded_sources:
            st.caption(source)
        
        if st.button("🗑️ Clear All Sources", use_container_width=True, key="clear_btn"):
            st.session_state.vector_store_manager.clear_vectorstore()
            st.session_state.loaded_sources = []
            st.session_state.chat_history = []
            st.session_state.vectorstore_ready = False
            st.success("✅ All sources cleared")
            st.rerun()
    else:
        st.info("No sources loaded yet. Load content from above! 👆")


# ============================================================================
# MAIN CHAT INTERFACE
# ============================================================================

st.header("💬 Chat with Your Content")

if not st.session_state.vectorstore_ready:
    st.info("👈 Load content from the sidebar to start chatting")
    st.markdown("""
    ### How to use:
    1. **Select a source type** (YouTube, PDF, or Web)
    2. **Provide input** (URL or file)
    3. **Click Load** to index the content
    4. **Ask questions** about your content
    
    The AI will answer with citations from your sources! 📚
    """)
else:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"], avatar=message.get("avatar", "🤖")):
            st.markdown(message["content"])

    # Chat input
    user_query = st.chat_input("Ask something about your content... 💭")

    if user_query:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query,
            "avatar": "👤",
        })

        # Display user message
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)

        # Generate response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("⏳ Generating response..."):
                vectorstore = st.session_state.vector_store_manager.get_vectorstore()
                
                if not vectorstore:
                    st.error("❌ Vector store lost. Please reload content.")
                else:
                    response, success = st.session_state.rag_engine.query(
                        vectorstore,
                        user_query
                    )

                    if success:
                        st.markdown(response)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": response,
                            "avatar": "🤖",
                        })
                    else:
                        error_msg = f"❌ {response}"
                        st.error(error_msg)
                        # Remove failed user message
                        st.session_state.chat_history.pop()


# ============================================================================
# FOOTER
# ============================================================================

st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("🔒 Production-Ready RAG")
with col2:
    st.caption("🧠 LangChain v1.0")
with col3:
    st.caption(f"⏰ {datetime.now().strftime('%Y-%m-%d %H:%M')}")