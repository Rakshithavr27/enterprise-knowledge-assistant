import os
import glob
from typing import List, Dict, Any
import fitz  # PyMuPDF
import docx
from tqdm import tqdm
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

class DocumentIngestionPipeline:
    """
    Ingestion pipeline to load, chunk, embed, and store enterprise documents in ChromaDB.
    """
    def __init__(self):
        """
        Initializes the SentenceTransformer embedding model and ChromaDB client.
        """
        print("Initializing Ingestion Pipeline...")
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.chroma_client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        self.collection = self.chroma_client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def load_documents(self, folder_path: str) -> List[Dict[str, Any]]:
        """
        Loads supported documents (.pdf, .txt, .docx, .md) from a folder.
        
        Args:
            folder_path: Path to the folder containing documents.
            
        Returns:
            A list of dicts, each with {"content": str, "metadata": {"source": filename, "page": int}}
        """
        documents = []
        if not os.path.exists(folder_path):
            print(f"Folder path not found: {folder_path}")
            return documents

        # Find all files in the directory
        file_patterns = ["*.pdf", "*.txt", "*.docx", "*.md"]
        files = []
        for pattern in file_patterns:
            files.extend(glob.glob(os.path.join(folder_path, pattern)))

        print(f"Found {len(files)} documents in '{folder_path}' to process.")

        for file_path in files:
            filename = os.path.basename(file_path)
            ext = os.path.splitext(filename)[1].lower()
            try:
                if ext == ".pdf":
                    # Load PDF
                    with fitz.open(file_path) as pdf_doc:
                        for page_num in range(len(pdf_doc)):
                            page = pdf_doc[page_num]
                            text = page.get_text()
                            if text.strip():
                                documents.append({
                                    "content": text,
                                    "metadata": {"source": filename, "page": page_num + 1}
                                })
                elif ext == ".docx":
                    # Load Word Document
                    doc = docx.Document(file_path)
                    text = "\n".join([para.text for para in doc.paragraphs])
                    if text.strip():
                        documents.append({
                            "content": text,
                            "metadata": {"source": filename, "page": 1}
                        })
                elif ext in [".txt", ".md"]:
                    # Load Text or Markdown Document
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    if text.strip():
                        documents.append({
                            "content": text,
                            "metadata": {"source": filename, "page": 1}
                        })
            except Exception as e:
                print(f"Error loading file {filename}: {str(e)}")

        print(f"Loaded {len(documents)} page/document objects.")
        return documents

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Splits documents into smaller chunks with overlap.
        
        Args:
            documents: List of loaded document dictionaries.
            
        Returns:
            A list of chunked document dictionaries with generated unique IDs.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len
        )
        
        chunks = []
        for doc in documents:
            content = doc["content"]
            source = doc["metadata"]["source"]
            page = doc["metadata"]["page"]
            
            # Split by double newlines first to keep embeddings highly focused on specific topics
            paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
            
            chunk_idx = 0
            for paragraph in paragraphs:
                split_texts = splitter.split_text(paragraph)
                for chunk_text in split_texts:
                    # Construct unique, deterministic chunk ID for upserts
                    chunk_id = f"{source}_p{page}_c{chunk_idx}"
                    chunks.append({
                        "content": chunk_text,
                        "metadata": {
                            "source": source,
                            "page": page,
                            "chunk_id": chunk_id
                        }
                    })
                    chunk_idx += 1
        
        print(f"Split documents into {len(chunks)} chunks.")
        return chunks

    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> List[List[float]]:
        """
        Generates dense vector representations for all chunks.
        
        Args:
            chunks: List of chunks with contents.
            
        Returns:
            A list of float lists representing embeddings.
        """
        if not chunks:
            return []
            
        print("Generating embeddings for chunks...")
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True
        )
        
        # Convert numpy embeddings to standard list of lists of floats
        return [emb.tolist() for emb in embeddings]

    def store_in_chromadb(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """
        Saves chunks, metadata, and embeddings into ChromaDB, overwriting duplicates.
        
        Args:
            chunks: List of chunk metadata dictionaries.
            embeddings: List of embedding vectors.
        """
        if not chunks:
            print("No chunks to store.")
            return

        print("Storing chunks in ChromaDB...")
        ids = [chunk["metadata"]["chunk_id"] for chunk in chunks]
        documents = [chunk["content"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        # Upsert documents to overwrite existing ones with the same IDs
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        print("ChromaDB storage sync completed successfully.")

    def ingest(self, folder_path: str) -> Dict[str, Any]:
        """
        Runs the full ingestion pipeline from directory to ChromaDB.
        
        Args:
            folder_path: Folder containing the documents to index.
            
        Returns:
            A dictionary containing status metadata.
        """
        print(f"--- Starting Ingestion Pipeline on folder: {folder_path} ---")
        try:
            documents = self.load_documents(folder_path)
            if not documents:
                return {
                    "status": "warning",
                    "message": "No documents found to ingest.",
                    "chunks_created": 0,
                    "documents": []
                }
            
            chunks = self.chunk_documents(documents)
            embeddings = self.generate_embeddings(chunks)
            self.store_in_chromadb(chunks, embeddings)
            
            unique_docs = list(set([doc["metadata"]["source"] for doc in documents]))
            
            return {
                "status": "success",
                "chunks_created": len(chunks),
                "documents": unique_docs
            }
        except Exception as e:
            print(f"Pipeline Ingestion Failed: {str(e)}")
            return {
                "status": "error",
                "message": str(e),
                "chunks_created": 0,
                "documents": []
            }
