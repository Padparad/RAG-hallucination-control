from pathlib import Path
import json
from pypdf import PdfReader
from tqdm import tqdm
import re

# project root = .../RAG-hallucination
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DOCS_DIR = PROJECT_ROOT / "data" / "raw_docs"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed_chunks" / "chunks.json"
METADATA_FILE = PROJECT_ROOT / "metadata.txt"

CHUNK_SIZE = 500
OVERLAP = 100

def is_good_chunk(text: str) -> bool:

    text_lower = text.lower()

    words = text.split()

    # Rule 1 — remove very short chunks
    if len(words) < 40:
        return False

    # Rule 2 — remove reference sections
    if "references" in text_lower:
        return False

    if "bibliography" in text_lower:
        return False

    # Rule 3 — remove number-heavy chunks
    numbers = re.findall(r'\d+', text)
    number_ratio = len(numbers) / max(len(words), 1)

    if number_ratio > 0.2:
        return False

    return True

def load_metadata():
    metadata = {}

    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue

            paper_id, title = line.split(":", 1)
            metadata[paper_id.strip()] = title.strip()

    return metadata


def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    text_parts = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)

    return "\n".join(text_parts)


def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    words = text.split()
    chunks = []

    start = 0
    step = chunk_size - overlap

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()

        if chunk_text:
            chunks.append(chunk_text)

        start += step

    return chunks


def process_documents():
    metadata = load_metadata()
    all_chunks = []

    kept_count = 0
    removed_count = 0

    pdf_files = sorted(RAW_DOCS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {RAW_DOCS_DIR}")

    for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):

        paper_id = pdf_path.stem

        text = extract_text_from_pdf(pdf_path)

        if not text.strip():
            print(f"Warning: no text extracted from {pdf_path.name}")
            continue

        chunks = split_into_chunks(text)

        for i, chunk in enumerate(chunks):

            if not is_good_chunk(chunk):
                removed_count += 1
                continue

            kept_count += 1

            chunk_data = {
                "chunk_id": f"{paper_id}_chunk_{i:04d}",
                "paper_id": paper_id,
                "paper_title": metadata.get(paper_id, ""),
                "text": chunk,

                # important — enriched text
                "retrieval_text":
                    f"Paper title: {metadata.get(paper_id, '')}\n"
                    f"Paper id: {paper_id}\n"
                    f"Content: {chunk}",

                "source_file": pdf_path.name
            }

            all_chunks.append(chunk_data)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"Chunks kept: {kept_count}")
    print(f"Chunks removed: {removed_count}")
    print(f"Saved {len(all_chunks)} chunks to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_documents()