from pathlib import Path
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_FILE = PROJECT_ROOT / "data" / "index" / "faiss.index"
METADATA_FILE = PROJECT_ROOT / "data" / "index" / "chunk_metadata.json"

MODEL_NAME = "all-MiniLM-L6-v2"


class Retriever:
    def __init__(self):
        print(f"Loading embedding model: {MODEL_NAME}")
        self.model = SentenceTransformer(MODEL_NAME)

        print("Loading FAISS index...")
        self.index = faiss.read_index(str(INDEX_FILE))

        print("Loading chunk metadata...")
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def embed_query(self, query: str) -> np.ndarray:
        embedding = self.model.encode([query], convert_to_numpy=True)
        return embedding.astype("float32")

    def search(self, query: str, top_k: int = 5):
        query_embedding = self.embed_query(query)
        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append({
                "score": float(dist),
                "chunk_id": chunk["chunk_id"],
                "paper_id": chunk["paper_id"],
                "paper_title": chunk["paper_title"],
                "text": chunk["text"]
            })

        return results

    def search_by_paper(self, query: str, paper_id: str, top_k: int = 5):
        query_embedding = self.embed_query(query)[0]

        filtered_chunks = []
        filtered_indices = []

        for i, chunk in enumerate(self.chunks):
            if chunk["paper_id"] == paper_id:
                filtered_chunks.append(chunk)
                filtered_indices.append(i)

        if not filtered_chunks:
            raise ValueError(f"No chunks found for paper_id={paper_id}")

        filtered_embeddings = []
        for idx in filtered_indices:
            vector = self.index.reconstruct(idx)
            filtered_embeddings.append(vector)

        filtered_embeddings = np.array(filtered_embeddings, dtype="float32")

        # L2 distance manually for filtered subset
        distances = np.linalg.norm(filtered_embeddings - query_embedding, axis=1)
        sorted_indices = np.argsort(distances)[:top_k]

        results = []
        for rank_idx in sorted_indices:
            chunk = filtered_chunks[rank_idx]
            dist = distances[rank_idx]
            results.append({
                "score": float(dist),
                "chunk_id": chunk["chunk_id"],
                "paper_id": chunk["paper_id"],
                "paper_title": chunk["paper_title"],
                "text": chunk["text"]
            })

        return results


if __name__ == "__main__":
    retriever = Retriever()

    query = "What is the main contribution of this paper?"

    print("\n=== Global Retrieval ===")
    global_results = retriever.search(query, top_k=3)
    for i, result in enumerate(global_results, 1):
        print(f"\nResult {i}")
        print(f"Paper: {result['paper_id']} - {result['paper_title']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Text preview: {result['text'][:300]}...")

    print("\n=== Paper-Specific Retrieval (paper_01) ===")
    paper_results = retriever.search_by_paper(query, paper_id="paper_01", top_k=3)
    for i, result in enumerate(paper_results, 1):
        print(f"\nResult {i}")
        print(f"Paper: {result['paper_id']} - {result['paper_title']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Text preview: {result['text'][:300]}...")