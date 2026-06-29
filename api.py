import os
import shutil
from typing import List, Optional
from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import chromadb

import config
from rag.pipeline import RAGPipeline
from rag.ingestion import DocumentIngestionPipeline

# Initialize FastAPI App
app = FastAPI(
    title="Enterprise Knowledge Assistant API",
    description="REST API for the Enterprise Knowledge Assistant RAG system",
    version="1.0.0"
)

# Add CORS middleware to allow integration from any frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize pipelines
pipeline = RAGPipeline()
ingestion_pipeline = DocumentIngestionPipeline()

# In-memory dictionary to hold conversation histories: conversation_id -> list of {"role": str, "content": str}
session_history = {}

# Ensure the upload directory exists
UPLOAD_DIR = "./data/sample_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Pydantic schemas for validation
class QueryRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None

class SourceInfo(BaseModel):
    document: str
    page: int

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    confidence: float
    is_answerable: bool

class HealthResponse(BaseModel):
    status: str
    documents_indexed: int

class IngestResponse(BaseModel):
    status: str
    chunks_created: int
    documents: List[str]

@app.post("/ask", response_model=QueryResponse)
async def ask_endpoint(request: QueryRequest):
    """
    RAG Query endpoint. Retrieves documents and generates an answer.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    try:
        # Retrieve history if conversation_id is provided
        history = []
        if request.conversation_id:
            history = session_history.setdefault(request.conversation_id, [])
            
        # Run pipeline
        result = pipeline.ask(request.question, conversation_history=history)
        
        # Save to history if conversation_id is provided
        if request.conversation_id:
            history.append({"role": "user", "content": request.question})
            history.append({"role": "assistant", "content": result["answer"]})
            
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(files: List[UploadFile] = File(...)):
    """
    Ingest uploaded documents into ChromaDB.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
        
    saved_files = []
    try:
        # Save the uploaded files to the folder
        for file in files:
            file_path = os.path.join(UPLOAD_DIR, file.filename)
            with open(file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            saved_files.append(file.filename)
            
        # Run the ingestion pipeline
        ingest_result = ingestion_pipeline.ingest(UPLOAD_DIR)
        
        if ingest_result["status"] == "error":
            raise HTTPException(status_code=500, detail=ingest_result["message"])
            
        return {
            "status": "success",
            "chunks_created": ingest_result["chunks_created"],
            "documents": ingest_result["documents"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")

@app.get("/health", response_model=HealthResponse)
async def health_endpoint():
    """
    Health check endpoint. Returns database indexing information.
    """
    try:
        # Check ChromaDB connection & count unique files
        client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        collection = client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Get count of unique source documents
        all_stored = collection.get(include=["metadatas"])
        unique_docs = set()
        if all_stored and all_stored["metadatas"]:
            for meta in all_stored["metadatas"]:
                if meta and "source" in meta:
                    unique_docs.add(meta["source"])
                    
        return {
            "status": "healthy",
            "documents_indexed": len(unique_docs)
        }
    except Exception as e:
        print(f"Health check check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "documents_indexed": 0
        }

if __name__ == "__main__":
    # Start FastAPI server on port 8000
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
