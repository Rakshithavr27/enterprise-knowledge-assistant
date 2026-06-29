import re
from typing import List, Dict, Any
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

import config

def tokenize(text: str) -> List[str]:
    """
    Splits text into lowercased alphanumeric tokens.
    """
    return re.findall(r'\w+', text.lower())

class SemanticRetriever:
    """
    Retriever class that performs semantic and hybrid search over documents stored in ChromaDB.
    """
    def __init__(self):
        """
        Initializes the persistent ChromaDB client and loading the embedding model.
        """
        print("Initializing Retriever...")
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.chroma_client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        self.collection = self.chroma_client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Performs standard dense vector semantic retrieval on ChromaDB.
        
        Args:
            query: The user search query.
            top_k: Number of documents to return.
            
        Returns:
            List of dicts: {"text": str, "source": str, "page": int, "score": float}
        """
        if self.collection.count() == 0:
            print("ChromaDB collection is empty.")
            return []

        # Embed the query
        query_embedding = self.embedding_model.encode(query).tolist()

        # Query ChromaDB (which returns distances in range [0, 2] for cosine)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved = []
        if results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            for doc, meta, dist in zip(docs, metadatas, distances):
                # Cosine similarity = 1.0 - cosine_distance
                score = max(0.0, min(1.0, 1.0 - dist))
                retrieved.append({
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", 1),
                    "score": score
                })

        return retrieved

    def hybrid_retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Combines Semantic search with BM25 keyword search using Reciprocal Rank Fusion (RRF).
        
        Args:
            query: The user query.
            top_k: Number of documents to return.
            
        Returns:
            List of dicts: {"text": str, "source": str, "page": int, "score": float}
        """
        total_docs = self.collection.count()
        if total_docs == 0:
            print("ChromaDB collection is empty. Returning empty list.")
            return []

        # Embed query first for semantic search and cosine similarity checks
        query_embedding = self.embedding_model.encode(query)

        # 1. Semantic retrieval (top 50 candidate matches)
        semantic_candidates_count = min(50, total_docs)
        results_semantic = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=semantic_candidates_count,
            include=["documents", "metadatas", "distances"]
        )

        semantic_ranks = {}
        semantic_details = {}
        if results_semantic and results_semantic["documents"] and results_semantic["documents"][0]:
            docs = results_semantic["documents"][0]
            metadatas = results_semantic["metadatas"][0]
            distances = results_semantic["distances"][0]
            
            # Retrieve standard ids to identify chunks
            ids = results_semantic["ids"][0]

            for rank_idx, (chunk_id, doc, meta, dist) in enumerate(zip(ids, docs, metadatas, distances)):
                rank = rank_idx + 1  # 1-indexed
                semantic_ranks[chunk_id] = rank
                semantic_details[chunk_id] = {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", 1)
                }

        # 2. BM25 Lexical Retrieval
        # Fetch all stored documents in ChromaDB to index BM25
        all_stored = self.collection.get(include=["documents", "metadatas"])
        all_ids = all_stored["ids"]
        all_docs = all_stored["documents"]
        all_metas = all_stored["metadatas"]

        tokenized_corpus = [tokenize(doc) for doc in all_docs]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = tokenize(query)
        bm25_scores = bm25.get_scores(tokenized_query)

        # Rank all documents by BM25 score
        bm25_ranked_indices = np.argsort(bm25_scores)[::-1]
        bm25_ranks = {}
        bm25_candidates_count = min(50, total_docs)

        for rank_idx in range(bm25_candidates_count):
            orig_idx = bm25_ranked_indices[rank_idx]
            # Skip if score is 0 (no overlap at all)
            if bm25_scores[orig_idx] <= 0:
                continue
            chunk_id = all_ids[orig_idx]
            bm25_ranks[chunk_id] = rank_idx + 1
            if chunk_id not in semantic_details:
                semantic_details[chunk_id] = {
                    "text": all_docs[orig_idx],
                    "source": all_metas[orig_idx].get("source", "unknown"),
                    "page": all_metas[orig_idx].get("page", 1)
                }

        # 3. Reciprocal Rank Fusion (RRF)
        # RRF Score = 1 / (60 + rank_semantic) + 1 / (60 + rank_bm25)
        rrf_scores = {}
        union_chunk_ids = set(semantic_ranks.keys()).union(set(bm25_ranks.keys()))
        
        # If no lexical matches and no semantic matches, return empty
        if not union_chunk_ids:
            return []

        for chunk_id in union_chunk_ids:
            rank_sem = semantic_ranks.get(chunk_id, float('inf'))
            rank_bm25 = bm25_ranks.get(chunk_id, float('inf'))
            
            score_sem = 1.0 / (60.0 + rank_sem) if rank_sem != float('inf') else 0.0
            score_bm25 = 1.0 / (60.0 + rank_bm25) if rank_bm25 != float('inf') else 0.0
            
            rrf_scores[chunk_id] = score_sem + score_bm25

        # Sort chunk IDs based on RRF scores in descending order
        sorted_chunks = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        top_k_chunks = sorted_chunks[:top_k]
        top_k_ids = [item[0] for item in top_k_chunks]

        # 4. Fetch details & compute exact cosine similarities for returned items
        # Let's get the embeddings of these top_k_ids to compute exact scores
        chunk_data = self.collection.get(ids=top_k_ids, include=["embeddings", "documents", "metadatas"])
        
        id_to_embeddings = {}
        if chunk_data and chunk_data.get("embeddings") is not None:
            for chunk_id, emb in zip(chunk_data["ids"], chunk_data["embeddings"]):
                id_to_embeddings[chunk_id] = emb

        hybrid_results = []
        for chunk_id, rrf_score in top_k_chunks:
            details = semantic_details[chunk_id]
            doc_embedding = id_to_embeddings.get(chunk_id)
            
            # Compute exact cosine similarity
            if doc_embedding is not None:
                q_arr = np.array(query_embedding)
                d_arr = np.array(doc_embedding)
                denom = np.linalg.norm(q_arr) * np.linalg.norm(d_arr)
                if denom > 0:
                    similarity_score = float(np.dot(q_arr, d_arr) / denom)
                else:
                    similarity_score = 0.0
                
                # Apply hybrid boost: if retrieved via BM25 with high rank, boost score slightly
                bm25_rank = bm25_ranks.get(chunk_id, float('inf'))
                if bm25_rank <= 3:
                    similarity_score += 0.05
                    
                # Clamp score
                similarity_score = max(0.0, min(1.0, similarity_score))
            else:
                # Fallback if embedding is missing
                similarity_score = 0.0

            hybrid_results.append({
                "text": details["text"],
                "source": details["source"],
                "page": details["page"],
                "score": similarity_score
            })

        return hybrid_results
