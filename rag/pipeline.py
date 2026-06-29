import os
from typing import List, Dict, Any, Generator, Tuple
import google.generativeai as genai

import config
from rag.retriever import SemanticRetriever
from rag.generator import AnswerGenerator

class RAGPipeline:
    """
    Orchestrator pipeline that binds the retriever and generator together,
    supporting query rewriting with conversation history.
    """
    SYSTEM_REWRITE_PROMPT = """You are a query rewriting assistant. Your job is to rewrite follow-up questions to be standalone, descriptive questions that contain all the necessary context from the conversation history, so they can be searched effectively in a vector database.

Rules:
- Output ONLY the rewritten standalone question. Do NOT add any introductions, explanations, or quotes.
- If the question is already a standalone question or does not need any context from the history, output the original question exactly.
"""

    def __init__(self):
        """
        Initializes retriever, generator, and the query rewriting model if configured.
        """
        self.retriever = SemanticRetriever()
        self.generator = AnswerGenerator()
        
        # State variables to hold streaming metadata
        self.last_retrieved_chunks = []
        self.last_confidence = 0.0
        self.last_is_answerable = False
        self.last_sources = []
        self.last_rewritten_query = ""

        if self.generator.configured:
            self.rewrite_model = genai.GenerativeModel(
                model_name=config.GEMINI_MODEL,
                system_instruction=self.SYSTEM_REWRITE_PROMPT
            )
        else:
            self.rewrite_model = None

    def _rewrite_query(self, question: str, conversation_history: List[Dict[str, str]] = None) -> str:
        """
        Rewrites the query if conversation history is available to handle follow-up questions.
        """
        if not conversation_history or len(conversation_history) == 0:
            return question

        if not self.rewrite_model:
            print("Query rewriting skipped (Gemini not configured). Using original question.")
            return question

        try:
            # Pass the last 3 turns (up to 6 messages) for context
            turns = conversation_history[-6:]
            history_str = ""
            for msg in turns:
                role = "User" if msg["role"] == "user" else "Assistant"
                history_str += f"{role}: {msg['content']}\n"
            
            prompt = f"""Conversation History:
{history_str}
Follow-up Question: {question}

Rewrite the follow-up question into a standalone search query:"""
            
            response = self.rewrite_model.generate_content(prompt)
            rewritten = response.text.strip()
            # Basic sanitization of quotes
            if rewritten.startswith('"') and rewritten.endswith('"'):
                rewritten = rewritten[1:-1]
            if rewritten.startswith("'") and rewritten.endswith("'"):
                rewritten = rewritten[1:-1]
                
            if rewritten:
                print(f"Query Rewriting: '{question}' -> '{rewritten}'")
                return rewritten
        except Exception as e:
            print(f"Error rewriting query: {str(e)}. Using original question.")
            
        return question

    def ask(self, question: str, conversation_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Orchestrates retrieval and generation for a question.
        
        Args:
            question: User's question.
            conversation_history: List of past messages.
            
        Returns:
            Dictionary matching the API/Streamlit output format.
        """
        # 1. Rewrite the query if context exists
        rewritten_query = self._rewrite_query(question, conversation_history)
        self.last_rewritten_query = rewritten_query

        # 2. Retrieve chunks (using the hybrid BM25 + Semantic search)
        chunks = self.retriever.hybrid_retrieve(rewritten_query, top_k=config.TOP_K_RESULTS)
        self.last_retrieved_chunks = chunks

        # 3. Generate answer
        result = self.generator.generate(rewritten_query, chunks)
        
        # Cache metadata
        self.last_confidence = result["confidence"]
        self.last_is_answerable = result["is_answerable"]
        self.last_sources = result["sources"]

        return result

    def ask_stream(self, question: str, conversation_history: List[Dict[str, str]] = None) -> Generator[str, None, None]:
        """
        Orchestrates retrieval and yields streaming tokens.
        Metadata is stored on self after retrieval.
        
        Args:
            question: User's question.
            conversation_history: List of past messages.
            
        Yields:
            str: Token chunks of the answer.
        """
        # 1. Rewrite the query if context exists
        rewritten_query = self._rewrite_query(question, conversation_history)
        self.last_rewritten_query = rewritten_query

        # 2. Retrieve chunks
        chunks = self.retriever.hybrid_retrieve(rewritten_query, top_k=config.TOP_K_RESULTS)
        self.last_retrieved_chunks = chunks

        # Cache metadata before yielding stream
        if not chunks:
            self.last_confidence = 0.0
            self.last_is_answerable = False
        else:
            scores = [chunk["score"] for chunk in chunks]
            self.last_confidence = sum(scores) / len(scores)
            self.last_is_answerable = max(scores) > config.CONFIDENCE_THRESHOLD

        seen_sources = set()
        self.last_sources = []
        for chunk in chunks:
            source_key = (chunk["source"], chunk["page"])
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                self.last_sources.append({
                    "document": chunk["source"],
                    "page": chunk["page"]
                })

        # 3. Stream from generator
        generator_stream = self.generator.generate_stream(rewritten_query, chunks)
        for token in generator_stream:
            yield token
