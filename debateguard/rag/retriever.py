from debateguard.rag.reranker import rerank_evidence
from rank_bm25 import BM25Okapi

from debateguard.rag.processor import process_all_evidence


class HybridRetriever:
    def __init__(self):
        print("Loading historical debate evidence...")

        self.documents = process_all_evidence()
        self.texts = [doc["content"] for doc in self.documents]

        print(f"Loaded {len(self.documents)} evidence chunks.")

        print("Building BM25 index...")
        tokenized = [text.lower().split() for text in self.texts]
        self.bm25 = BM25Okapi(tokenized)

        print("BM25 retrieval is ready.")


    def retrieve(self, query, top_k=5):
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)

        query_lower = query.lower()

        # When investigating Objective MAD failures,
        # search only incorrect Objective MAD evidence.
        if (
            "objective" in query_lower
            and any(word in query_lower for word in ["fail", "failure", "failed", "masking"])
        ):
            candidate_indices = [
                i for i, doc in enumerate(self.documents)
                if (
                    doc["metadata"]["experiment"] == "Objective MAD"
                    and doc["metadata"]["correct"] is False
                )
            ]
        else:
            candidate_indices = list(range(len(self.documents)))

        ranking = sorted(
            candidate_indices,
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranking[:top_k]:
            doc = self.documents[index]
            metadata = doc["metadata"]

            results.append({
                "content": doc["content"],
                "metadata": metadata,
                "score": float(scores[index]),
                "citation": (
                    f"{metadata['experiment']} | "
                    f"Question ID {metadata['question_id']} | "
                    f"Round {metadata['round']} | "
                    f"{metadata['agent']}"
                )
            })

        return rerank_evidence(query, results, top_k=top_k)


if __name__ == "__main__":
    retriever = HybridRetriever()

    query = "Why did objective masking fail?"

    results = retriever.retrieve(query, top_k=5)

    print("\nRETRIEVAL RESULTS")

    for result in results:
        print("\nCitation:", result["citation"])
        print("Score:", round(result["score"], 5))
        print("Evidence:", result["content"][:500])
