import time
import os
from typing import List, Dict, Any
from tabulate import tabulate

import config
from rag.ingestion import DocumentIngestionPipeline
from rag.pipeline import RAGPipeline

# Define the 10 evaluation test cases
TEST_CASES = [
    {
        "id": 1,
        "category": "Factual (HR)",
        "question": "How many paid leaves are employees eligible for annually?",
        "expected_source": "HR_Policy.txt",
        "key_facts": ["24", "paid leaves"],
        "should_be_answerable": True
    },
    {
        "id": 2,
        "category": "Factual (HR)",
        "question": "What is the policy for sick leave?",
        "expected_source": "HR_Policy.txt",
        "key_facts": ["10 days"],
        "should_be_answerable": True
    },
    {
        "id": 3,
        "category": "Policy (HR)",
        "question": "Can I work from home 4 days a week?",
        "expected_source": "HR_Policy.txt",
        "key_facts": ["3 days", "manager approval"],
        "should_be_answerable": True
    },
    {
        "id": 4,
        "category": "Factual (HR)",
        "question": "When are annual performance reviews conducted?",
        "expected_source": "HR_Policy.txt",
        "key_facts": ["December"],
        "should_be_answerable": True
    },
    {
        "id": 5,
        "category": "Factual (IT)",
        "question": "What are the password requirements for IT security?",
        "expected_source": "IT_Guidelines.txt",
        "key_facts": ["12 characters", "uppercase", "lowercase", "numbers"],
        "should_be_answerable": True
    },
    {
        "id": 6,
        "category": "Factual (IT)",
        "question": "How do I connect to VPN for remote work?",
        "expected_source": "IT_Guidelines.txt",
        "key_facts": ["Cisco AnyConnect", "VPN"],
        "should_be_answerable": True
    },
    {
        "id": 7,
        "category": "Factual (FAQ)",
        "question": "What is the product refund policy window?",
        "expected_source": "Customer_FAQ.txt",
        "key_facts": ["30 days"],
        "should_be_answerable": True
    },
    {
        "id": 8,
        "category": "Factual (FAQ)",
        "question": "What are the customer support operating hours?",
        "expected_source": "Customer_FAQ.txt",
        "key_facts": ["9AM-6PM", "Monday-Friday"],
        "should_be_answerable": True
    },
    {
        "id": 9,
        "category": "Policy (IT)",
        "question": "Can I install unauthorized games on my work laptop?",
        "expected_source": "IT_Guidelines.txt",
        "key_facts": ["no unauthorized software", "unauthorized software"],
        "should_be_answerable": True
    },
    {
        "id": 10,
        "category": "No Answer in Docs",
        "question": "How do I claim reimbursement for business travel lunch expenses?",
        "expected_source": None,
        "key_facts": [],
        "should_be_answerable": False
    }
]

def run_evaluation():
    print("=== STARTING RAG SYSTEM EVALUATION ===")
    
    # 1. Initialize and run ingestion to ensure DB is populated
    print("\n[Step 1/3] Ensuring sample documents are ingested...")
    ingestor = DocumentIngestionPipeline()
    ingest_result = ingestor.ingest("./data/sample_docs")
    print(f"Ingestion result: {ingest_result}")
    
    # 2. Initialize RAG Pipeline
    print("\n[Step 2/3] Initializing RAG Pipeline...")
    pipeline = RAGPipeline()
    
    # 3. Execute test cases
    print("\n[Step 3/3] Running evaluation test cases...")
    results = []
    
    for case in TEST_CASES:
        print(f"\nRunning Test Case #{case['id']} ({case['category']}): '{case['question']}'")
        
        start_time = time.time()
        response = pipeline.ask(case["question"])
        elapsed = time.time() - start_time
        
        answer = response["answer"]
        sources = response["sources"]
        confidence = response["confidence"]
        is_answerable = response["is_answerable"]
        
        # Check 1: Retrieved Correctly
        retrieved_correctly = False
        if case["expected_source"] is None:
            retrieved_correctly = (len(sources) == 0 or confidence < config.CONFIDENCE_THRESHOLD)
        else:
            # Check if expected source file is in retrieved sources list
            retrieved_source_names = [src["document"] for src in sources]
            retrieved_correctly = case["expected_source"] in retrieved_source_names

        # Check 2: Answer Contains Key Facts
        contains_key_facts = True
        missing_facts = []
        if case["should_be_answerable"]:
            for fact in case["key_facts"]:
                if fact.lower() not in answer.lower():
                    contains_key_facts = False
                    missing_facts.append(fact)
        else:
            contains_key_facts = "could not find information" in answer.lower() or "team directly" in answer.lower()

        # Check 3: Hallucination Check
        # Did it claim to answer when it shouldn't have?
        hallucination_check = True
        if not case["should_be_answerable"]:
            # If it's unanswerable, it shouldn't state it answered, and is_answerable should be False
            if is_answerable or not ("could not find information" in answer.lower() or "team directly" in answer.lower()):
                hallucination_check = False # Hallucination detected: gave an answer when context doesn't contain it
        else:
            # If it is answerable, did it produce a default 'not found' message?
            if "could not find information" in answer.lower() or "team directly" in answer.lower():
                # Not a hallucination per-se, but a false negative. Let's mark Hallucination Check as True (since it didn't lie)
                pass

        results.append({
            "id": case["id"],
            "category": case["category"],
            "question": case["question"][:40] + "...",
            "retrieved_ok": "Yes" if retrieved_correctly else "No",
            "facts_ok": "Yes" if contains_key_facts else f"No (Missing: {missing_facts})",
            "no_hallucination": "Pass" if hallucination_check else "Fail (Hallucinated)",
            "time_sec": f"{elapsed:.2f}s",
            "confidence": f"{confidence:.2f}"
        })
        
        print(f"-> Answer: {answer}")
        print(f"-> Confidence: {confidence:.2f} | Answerable: {is_answerable}")
        print(f"-> Retrieved Correctly: {retrieved_correctly} | Facts OK: {contains_key_facts} | No Hallucination: {hallucination_check} | Time: {elapsed:.2f}s")
        
    # 4. Print Summary Table
    print("\n=== EVALUATION REPORT SUMMARY ===")
    headers = ["ID", "Category", "Question", "Retrieved OK", "Facts OK", "No Hallucination", "Latency", "Confidence"]
    table_data = [
        [r["id"], r["category"], r["question"], r["retrieved_ok"], r["facts_ok"], r["no_hallucination"], r["time_sec"], r["confidence"]]
        for r in results
    ]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    
    # Calculate statistics
    total = len(TEST_CASES)
    retrieved_ok_count = sum(1 for r in results if r["retrieved_ok"] == "Yes")
    facts_ok_count = sum(1 for r in results if r["facts_ok"] == "Yes")
    hallucination_pass_count = sum(1 for r in results if r["no_hallucination"] == "Pass")
    
    print(f"\n--- METRICS SUMMARY ---")
    print(f"Retrieval Accuracy (Recall): {retrieved_ok_count}/{total} ({retrieved_ok_count/total*100:.1f}%)")
    print(f"Fact Match Accuracy: {facts_ok_count}/{total} ({facts_ok_count/total*100:.1f}%)")
    print(f"Anti-Hallucination Safety: {hallucination_pass_count}/{total} ({hallucination_pass_count/total*100:.1f}%)")

if __name__ == "__main__":
    run_evaluation()
