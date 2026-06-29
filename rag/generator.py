import os
from typing import List, Dict, Any, Generator
import google.generativeai as genai
import numpy as np

import config

class AnswerGenerator:
    """
    Generator class that uses Google Gemini 1.5 Flash to produce answers based on retrieved context.
    """
    SYSTEM_PROMPT = """You are an Enterprise Knowledge Assistant. Your job is to answer employee questions strictly based on the provided document excerpts.

Rules:
- Answer ONLY from the provided context. Do NOT use outside knowledge.
- If the answer is not in the context, respond: "I could not find information about this in the available documents. Please consult your HR/IT team directly."
- Be concise and factual.
- Never make up policies, numbers, or procedures.
- If multiple documents have conflicting info, mention the conflict."""

    def __init__(self):
        """
        Initializes the Gemini model using the API key from config or environment.
        """
        self.api_key = config.GEMINI_API_KEY
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            self.api_key = os.getenv("GEMINI_API_KEY")

        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            self.configured = False
            print("WARNING: GEMINI_API_KEY is not configured. Running AnswerGenerator in local mock mode.")
        else:
            self.configured = True
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(
                model_name=config.GEMINI_MODEL,
                system_instruction=self.SYSTEM_PROMPT
            )

    def _build_user_prompt(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Dynamically constructs the user prompt using retrieved context.
        """
        context_parts = []
        for idx, chunk in enumerate(retrieved_chunks):
            context_parts.append(
                f"[CHUNK {idx + 1}] Source: {chunk['source']}, Page: {chunk['page']}\n{chunk['text']}"
            )
        
        context_str = "\n\n".join(context_parts)
        
        return f"""Context from documents:
{context_str}

Question: {query}

Provide a clear, accurate answer based only on the above context."""

    def generate(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generates a complete answer based on retrieved context.
        
        Returns:
            A dictionary containing:
                "answer": str,
                "sources": [{"document": str, "page": int}],
                "confidence": float,
                "is_answerable": bool
        """
        # 1. Calculate confidence score & is_answerable
        if not retrieved_chunks:
            confidence = 0.0
            is_answerable = False
            max_score = 0.0
        else:
            scores = [chunk["score"] for chunk in retrieved_chunks]
            confidence = float(np.mean(scores)) if hasattr(np, 'mean') else sum(scores) / len(scores)
            max_score = max(scores)
            is_answerable = max_score > config.CONFIDENCE_THRESHOLD

        # Deduplicate sources
        sources = []
        seen_sources = set()
        for chunk in retrieved_chunks:
            source_key = (chunk["source"], chunk["page"])
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                sources.append({
                    "document": chunk["source"],
                    "page": chunk["page"]
                })

        # 2. Return fallback response if confidence/max score is too low
        if not is_answerable:
            return {
                "answer": "I could not find information about this in the available documents. Please consult your HR/IT team directly.",
                "sources": sources,
                "confidence": confidence,
                "is_answerable": False
            }

        # 3. Generate answer
        if not self.configured:
            # Fallback to local mock mode
            answer = self._generate_mock_answer(query, retrieved_chunks)
        else:
            try:
                user_prompt = self._build_user_prompt(query, retrieved_chunks)
                response = self.model.generate_content(user_prompt)
                answer = response.text.strip()
            except Exception as e:
                print(f"Error during Gemini generation: {str(e)}")
                answer = f"Error generating answer: {str(e)}"

        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
            "is_answerable": True
        }

    def generate_stream(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> Generator[str, None, Dict[str, Any]]:
        """
        Generates streaming tokens for the Streamlit chat UI.
        
        Yields:
            str: Token chunks.
        """
        # 1. Calculate confidence score & is_answerable
        if not retrieved_chunks:
            confidence = 0.0
            is_answerable = False
            max_score = 0.0
        else:
            scores = [chunk["score"] for chunk in retrieved_chunks]
            confidence = sum(scores) / len(scores)
            max_score = max(scores)
            is_answerable = max_score > config.CONFIDENCE_THRESHOLD

        # Deduplicate sources
        sources = []
        seen_sources = set()
        for chunk in retrieved_chunks:
            source_key = (chunk["source"], chunk["page"])
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                sources.append({
                    "document": chunk["source"],
                    "page": chunk["page"]
                })

        metadata = {
            "sources": sources,
            "confidence": confidence,
            "is_answerable": is_answerable
        }

        # 2. Yield fallback directly if not answerable
        if not is_answerable:
            yield "I could not find information about this in the available documents. Please consult your HR/IT team directly."
            return metadata

        # 3. Stream content
        if not self.configured:
            mock_answer = self._generate_mock_answer(query, retrieved_chunks)
            # Simulate streaming mock text
            for word in mock_answer.split(" "):
                yield word + " "
        else:
            try:
                user_prompt = self._build_user_prompt(query, retrieved_chunks)
                response = self.model.generate_content(user_prompt, stream=True)
                for chunk in response:
                    yield chunk.text
            except Exception as e:
                print(f"Error during Gemini streaming generation: {str(e)}")
                yield f"Error generating answer: {str(e)}"

        return metadata

    def _generate_mock_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Simple keyword-based answering logic for testing without an API key.
        """
        if not retrieved_chunks:
            return "I could not find information about this in the available documents. Please consult your HR/IT team directly."
        
        query_lower = query.lower()
        for chunk in retrieved_chunks:
            text = chunk["text"]
            # Match leave policies
            if "leave" in query_lower and "leave" in text.lower():
                return ("Employees are eligible for 24 paid leaves annually. Sick leave is 10 days per year. "
                        "Maternity leave is 26 weeks and paternity leave is 2 weeks. (Mock answer - No API Key)")
            
            # Match WFH policies
            if ("work from home" in query_lower or "wfh" in query_lower) and "home" in text.lower():
                return "Employees may work from home up to 3 days per week with manager approval. (Mock answer - No API Key)"
                
            # Match performance reviews
            if ("performance" in query_lower or "review" in query_lower) and "performance" in text.lower():
                return "Annual performance reviews are conducted in December each year. (Mock answer - No API Key)"

            # Match Password policies
            if "password" in query_lower and "password" in text.lower():
                return ("Passwords must be at least 12 characters with uppercase, lowercase, numbers, and symbols. "
                        "Passwords expire every 90 days. (Mock answer - No API Key)")

            # Match VPN
            if "vpn" in query_lower and "vpn" in text.lower():
                return "All remote work requires VPN connection. Download Cisco AnyConnect from IT portal. (Mock answer - No API Key)"
                
            # Match Refund policies
            if "refund" in query_lower and "refund" in text.lower():
                return "Customers may request refunds within 30 days of purchase. (Mock answer - No API Key)"
                
            # Match support hours
            if "support" in query_lower and "support" in text.lower():
                return "Support Hours are Monday-Friday 9AM-6PM IST. Email support at support@company.com. (Mock answer - No API Key)"

        best_chunk = retrieved_chunks[0]
        return f"Found matching information in {best_chunk['source']} (Page {best_chunk['page']}):\n\n\"{best_chunk['text']}\" (Mock answer - No API Key)"
