from pathlib import Path
import json

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
from src.retrieval.retriever import Retriever

client = OpenAI()
retriever = Retriever()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_FILE = PROJECT_ROOT / "data" / "evaluation" / "questions.json"
OUTPUT_FILE = PROJECT_ROOT / "data" / "evaluation" / "baseline_results.json"

def build_prompt(method_name, query, context):
    if method_name == "baseline":
        return f"""
You are an academic assistant.

Answer ONLY using the provided context.

If the answer is not found in the context, say:
"I don't know based on the provided text."

Context:
{context}

Question:
{query}

Answer:
"""

    elif method_name == "strict_grounding":
        return f"""
You are an academic assistant.

Your task is to answer the question using ONLY the provided context.

Rules:
1. Do not use outside knowledge.
2. Do not guess.
3. If the context does not clearly support the answer, say exactly:
"I don't know based on the provided text."
4. Keep the answer concise and factual.

Context:
{context}

Question:
{query}

Answer:
"""

    elif method_name == "citation_enforced":
        return f"""
You are an academic assistant.

Answer the question using ONLY the provided context.

Rules:
1. Do not use outside knowledge.
2. Do not guess.
3. If the answer is not supported by the context, say exactly:
"I don't know based on the provided text."
4. After the answer, provide a short supporting quote copied from the context.

Use this format exactly:

Answer: <your answer>
Evidence: <short quote from context>

Context:
{context}

Question:
{query}
"""

    elif method_name == "confidence_refusal":
        return f"""
You are an academic assistant.

Answer ONLY using the provided context.

Rules:
1. If the context is incomplete, vague, or only weakly related to the question, say exactly:
"I don't know based on the provided text."
2. Do not infer beyond the provided text.
3. Prefer refusal over unsupported claims.

Context:
{context}

Question:
{query}

Answer:
"""

    elif method_name == "self_verification":
        return f"""
You are an academic assistant.

First answer the question using ONLY the provided context.
Then verify whether the answer is fully supported by the context.

Rules:
1. Do not use outside knowledge.
2. If the answer is not fully supported, output exactly:
Final Answer: I don't know based on the provided text.
3. Otherwise, output:
Draft Answer: ...
Verification: supported / unsupported
Final Answer: ...

Context:
{context}

Question:
{query}
"""

    else:
        raise ValueError(f"Unknown method_name: {method_name}")


def generate_answer(query, paper_id=None, top_k=5, method_name="baseline"):
    if paper_id:
        results = retriever.search_by_paper(
            query,
            paper_id=paper_id,
            top_k=top_k
        )
    else:
        results = retriever.search(query, top_k=top_k)

    context = "\n\n".join(r["text"] for r in results)
    prompt = build_prompt(method_name, query, context)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    answer = response.choices[0].message.content
    return answer, results

def run_batch_evaluation(method_name="baseline"):
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    output_file = PROJECT_ROOT / "data" / "evaluation" / f"{method_name}_results.json"
    all_results = []

    for i, item in enumerate(questions, 1):
        paper_id = item["paper_id"]
        question = item["question"]

        print(f"\n[{i}/{len(questions)}] Method={method_name} | Paper={paper_id}")
        print(f"Question: {question}")

        answer, retrieved_sources = generate_answer(
            query=question,
            paper_id=paper_id,
            top_k=5,
            method_name=method_name
        )

        result = {
            "method": method_name,
            "paper_id": paper_id,
            "question": question,
            "answer": answer,
            "retrieved_sources": [
                {
                    "chunk_id": r["chunk_id"],
                    "paper_id": r["paper_id"],
                    "paper_title": r["paper_title"],
                    "score": r["score"],
                    "text": r["text"]
                }
                for r in retrieved_sources
            ]
        }

        all_results.append(result)

        print("Answer:")
        print(answer)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved batch results to: {output_file}")

if __name__ == "__main__":
#    run_batch_evaluation()
#    run_batch_evaluation(method_name="strict_grounding")
#    run_batch_evaluation(method_name="citation_enforced")
#    run_batch_evaluation(method_name="confidence_refusal")
    run_batch_evaluation(method_name="self_verification")