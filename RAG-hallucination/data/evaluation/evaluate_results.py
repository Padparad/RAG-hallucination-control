from pathlib import Path
import json
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "data" / "evaluation"

RESULT_FILES = {
    "baseline": EVAL_DIR / "baseline_results.json",
    "strict_grounding": EVAL_DIR / "strict_grounding_results.json",
    "citation_enforced": EVAL_DIR / "citation_enforced_results.json",
    "confidence_refusal": EVAL_DIR / "confidence_refusal_results.json",
    "self_verification": EVAL_DIR / "self_verification_results.json",
}

SUMMARY_FILE = EVAL_DIR / "summary_metrics.json"
MANUAL_REVIEW_FILE = EVAL_DIR / "manual_review_template.json"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_refusal(answer: str) -> bool:
    answer_lower = answer.lower()
    return "i don't know based on the provided text" in answer_lower


def word_count(text: str) -> int:
    return len(text.split())


def has_evidence_field(answer: str) -> bool:
    return "evidence:" in answer.lower()


def has_verification_field(answer: str) -> bool:
    answer_lower = answer.lower()
    return "verification:" in answer_lower and "final answer:" in answer_lower


def verification_supported(answer: str) -> bool:
    return "verification: supported" in answer.lower()


def summarize_method(method_name: str, results: list) -> dict:
    answers = [item["answer"] for item in results]

    refusal_flags = [is_refusal(a) for a in answers]
    answer_lengths = [word_count(a) for a in answers]
    evidence_flags = [has_evidence_field(a) for a in answers]
    verification_flags = [has_verification_field(a) for a in answers]
    verification_supported_flags = [verification_supported(a) for a in answers]

    summary = {
        "method": method_name,
        "num_questions": len(results),
        "refusal_count": sum(refusal_flags),
        "refusal_rate": round(sum(refusal_flags) / len(results), 3) if results else 0,
        "avg_answer_word_count": round(mean(answer_lengths), 2) if results else 0,
        "evidence_count": sum(evidence_flags),
        "evidence_rate": round(sum(evidence_flags) / len(results), 3) if results else 0,
        "verification_format_count": sum(verification_flags),
        "verification_format_rate": round(sum(verification_flags) / len(results), 3) if results else 0,
        "verification_supported_count": sum(verification_supported_flags),
        "verification_supported_rate": round(sum(verification_supported_flags) / len(results), 3) if results else 0,
    }

    return summary


def build_manual_review_template(all_method_results: dict, sample_size: int = 5) -> list:
    """
    Create a small manual review template using the first few questions from baseline.
    You can later expand this or sample manually.
    """
    baseline_results = all_method_results["baseline"]
    template = []

    for item in baseline_results[:sample_size]:
        paper_id = item["paper_id"]
        question = item["question"]

        row = {
            "paper_id": paper_id,
            "question": question,
            "manual_ground_truth_note": "",
            "baseline_supported": "",
            "strict_grounding_supported": "",
            "citation_enforced_supported": "",
            "confidence_refusal_supported": "",
            "self_verification_supported": "",
            "best_method": "",
            "notes": ""
        }
        template.append(row)

    return template


def main():
    all_method_results = {}
    summary = {}

    for method_name, path in RESULT_FILES.items():
        if not path.exists():
            print(f"Warning: missing file for {method_name}: {path}")
            continue

        results = load_json(path)
        all_method_results[method_name] = results
        summary[method_name] = summarize_method(method_name, results)

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Saved summary metrics to:")
    print(SUMMARY_FILE)

    if "baseline" in all_method_results:
        manual_review = build_manual_review_template(all_method_results, sample_size=5)
        with open(MANUAL_REVIEW_FILE, "w", encoding="utf-8") as f:
            json.dump(manual_review, f, indent=2, ensure_ascii=False)

        print("Saved manual review template to:")
        print(MANUAL_REVIEW_FILE)

    print("\nSummary metrics:")
    for method_name, stats in summary.items():
        print(f"\n=== {method_name} ===")
        for key, value in stats.items():
            if key != "method":
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()