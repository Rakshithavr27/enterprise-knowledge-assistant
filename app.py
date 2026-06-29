import os
import shutil
import streamlit as st
import chromadb

import config
from rag.pipeline import RAGPipeline
from rag.ingestion import DocumentIngestionPipeline

# Page configuration
st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="🏢",
    layout="wide"
)

# Custom styles to enhance UI premium feel
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
    .sidebar .sidebar-content {
        background-color: #1e293b;
        color: white;
    }
    .main-title {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 2.5rem;
        font-weight: 800;
        color: #1e293b;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-family: 'Inter', sans-serif;
        color: #64748b;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()
if "ingestion_pipeline" not in st.session_state:
    st.session_state.ingestion_pipeline = DocumentIngestionPipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []

# Define directories
UPLOAD_DIR = "./data/sample_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def get_ingested_documents():
    """
    Retrieves the list of unique document sources currently in ChromaDB.
    """
    try:
        client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        collection = client.get_or_create_collection(name=config.COLLECTION_NAME)
        all_stored = collection.get(include=["metadatas"])
        if all_stored and all_stored["metadatas"]:
            return sorted(list(set(m["source"] for m in all_stored["metadatas"] if m and "source" in m)))
    except Exception as e:
        st.sidebar.error(f"Error loading ingested document list: {str(e)}")
    return []

# Sidebar implementation
st.sidebar.title("⚙️ Operations Panel")

# File uploader
uploaded_files = st.sidebar.file_uploader(
    "Upload Documents (.pdf, .txt, .docx, .md)",
    type=["pdf", "txt", "docx", "md"],
    accept_multiple_files=True
)

if st.sidebar.button("📂 Ingest Documents", use_container_width=True):
    if not uploaded_files:
        st.sidebar.warning("Please upload one or more files first.")
    else:
        # Step progress UI
        progress_bar = st.sidebar.progress(0.0)
        status_text = st.sidebar.empty()
        
        status_text.text("1/4: Saving uploaded files...")
        progress_bar.progress(0.25)
        
        # Save files to UPLOAD_DIR
        for uploaded_file in uploaded_files:
            file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
            with open(file_path, "wb") as f:
                shutil.copyfileobj(uploaded_file, f)
                
        status_text.text("2/4: Chunking and analyzing...")
        progress_bar.progress(0.50)
        
        # Run Ingestion Pipeline
        status_text.text("3/4: Generating vector embeddings...")
        progress_bar.progress(0.75)
        result = st.session_state.ingestion_pipeline.ingest(UPLOAD_DIR)
        
        status_text.text("4/4: Finalizing ChromaDB indexing...")
        progress_bar.progress(1.0)
        
        if result["status"] == "success":
            st.sidebar.success(f"Success! Indexed {result['chunks_created']} chunks from {len(result['documents'])} documents.")
        elif result["status"] == "warning":
            st.sidebar.warning(result["message"])
        else:
            st.sidebar.error(f"Ingestion failed: {result['message']}")
            
        status_text.empty()
        progress_bar.empty()

# Dynamic document display
st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 Indexed Documents")
docs = get_ingested_documents()
if docs:
    for doc in docs:
        st.sidebar.markdown(f"- 📄 `{doc}`")
else:
    st.sidebar.info("No documents indexed yet. Upload files to start.")

# Reset Chat Button
st.sidebar.markdown("---")
if st.sidebar.button("🗑️ Clear Chat History", use_container_width=True):
    st.session_state.messages = []
    st.sidebar.success("Chat history cleared!")
    st.rerun()

# Main UI layout
st.markdown("<div class='main-title'>🏢 Enterprise Knowledge Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Instant, secure access to your company's HR, IT, and FAQs — built strictly on verified documentation.</div>", unsafe_allow_html=True)

# Edge case: No documents in DB
if not docs:
    st.info("👋 Welcome! Currently, there are no documents indexed in the vector store. "
            "Please use the side operations panel to upload and ingest policies (like HR/IT docs) to begin querying.")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display sources & metadata for assistant responses
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            with st.expander("📚 Sources"):
                for src in message["sources"]:
                    st.markdown(f"- **{src['document']}** (Page {src['page']})")
                
                st.write(f"Confidence Score: {message['confidence']:.2f}")
                st.progress(message["confidence"])
                
            if message["confidence"] < 0.5:
                st.warning("⚠️ Low confidence: The answer was generated from low-relevance document chunks.")

# Chat input
if prompt := st.chat_input("Ask about policies, procedures, leaves, passwords..."):
    # Display user input
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Append to session state
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Generate assistant streaming response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        # Capture current conversation history for context query-rewriting
        # Pass the message history as a list of dicts
        history = [{"role": msg["role"], "content": msg["content"]} for msg in st.session_state.messages[:-1]]
        
        # Initialize the pipeline stream
        stream = st.session_state.pipeline.ask_stream(prompt, conversation_history=history)
        
        for token in stream:
            full_response += token
            response_placeholder.markdown(full_response + "▌")
        
        response_placeholder.markdown(full_response)
        
        # Retrieve metadata stored after execution
        sources = st.session_state.pipeline.last_sources
        confidence = st.session_state.pipeline.last_confidence
        is_answerable = st.session_state.pipeline.last_is_answerable
        
        # Render sources expander
        if sources:
            with st.expander("📚 Sources"):
                for src in sources:
                    st.markdown(f"- **{src['document']}** (Page {src['page']})")
                
                st.write(f"Confidence Score: {confidence:.2f}")
                st.progress(confidence)
        
        if confidence < 0.5:
            st.warning("⚠️ Low confidence: The answer was generated from low-relevance document chunks.")
            
        # Append response to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources,
            "confidence": confidence,
            "is_answerable": is_answerable
        })
        
        # Force rerun to sync sidebar and layout
        st.rerun()
