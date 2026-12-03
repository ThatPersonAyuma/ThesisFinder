"""Evaluasi relevansi pencarian sederhana: 10 query sampel + MRR, Precision@5, NDCG@10.

Cara menjalankan:
    python -m src.pipeline.eval_relevance
"""

import math
from src.pipeline.search_pipeline import search_papers

# 10 query sampel beserta kata kunci penanda relevansi (graded relevance:
# 2 = sangat relevan / cocok di title, 1 = relevan / cocok di abstract, 0 = tidak relevan).
SAMPLE_QUERIES = [
    {"query": "graph neural network", "must_match": ["graph", "neural"]},
    {"query": "transformer attention mechanism", "must_match": ["transformer", "attention"]},
    {"query": "reinforcement learning policy gradient", "must_match": ["reinforcement", "policy"]},
    {"query": "convolutional neural network image classification", "must_match": ["convolutional", "image"]},
    {"query": "large language model fine tuning", "must_match": ["language model", "fine"]},
    {"query": "federated learning privacy", "must_match": ["federated", "privacy"]},
    {"query": "diffusion model image generation", "must_match": ["diffusion", "generation"]},
    {"query": "object detection yolo faster rcnn", "must_match": ["object detection"]},
    {"query": "sentiment analysis natural language processing", "must_match": ["sentiment"]},
    {"query": "quantum computing entanglement", "must_match": ["quantum", "entanglement"]},
]


def judge_relevance(doc: dict, must_match: list[str]) -> int:
    """Beri skor relevansi 2 (title), 1 (abstract), atau 0 (tidak cocok)."""
    title = (doc.get("title") or "").lower()
    abstract = (doc.get("abstract") or "").lower()
    if all(term in title for term in must_match):
        return 2
    if all(term in title or term in abstract for term in must_match):
        return 1
    return 0


def calc_mrr(rels: list[int]) -> float:
    for idx, r in enumerate(rels, start=1):
        if r > 0:
            return 1.0 / idx
    return 0.0


def calc_precision_at_k(rels: list[int], k: int = 5) -> float:
    top = rels[:k]
    if not top:
        return 0.0
    return sum(1 for r in top if r > 0) / k


def calc_ndcg_at_k(rels: list[int], k: int = 10) -> float:
    top = rels[:k]
    dcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(top))
    ideal = sorted(top, reverse=True)
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_modes(modes=("vsm", "bm25f", "hybrid"), queries=None, pipeline=None) -> dict:
    """Evaluasi semua mode pencarian terhadap 10 query sampel."""
    queries = queries or SAMPLE_QUERIES
    summary = {}

    for mode in modes:
        mrr_scores, p5_scores, ndcg10_scores, latencies = [], [], [], []
        for item in queries:
            resp = search_papers(
                query=item["query"],
                mode=mode,
                top_k=10,
                pipeline=pipeline,
            )
            rels = [judge_relevance(doc, item["must_match"]) for doc in resp["results"]]
            mrr_scores.append(calc_mrr(rels))
            p5_scores.append(calc_precision_at_k(rels, k=5))
            ndcg10_scores.append(calc_ndcg_at_k(rels, k=10))
            latencies.append(resp["elapsed_ms"])

        n = len(queries)
        summary[mode] = {
            "mrr": round(sum(mrr_scores) / n, 4),
            "precision_at_5": round(sum(p5_scores) / n, 4),
            "ndcg_at_10": round(sum(ndcg10_scores) / n, 4),
            "avg_ms": round(sum(latencies) / n, 2),
        }
    return summary


def main():
    summary = evaluate_modes()
    print(f"Evaluasi {len(SAMPLE_QUERIES)} query sampel:")
    print(f"{'Mode':<10} | {'MRR':>8} | {'P@5':>8} | {'NDCG@10':>8} | {'Avg ms':>8}")
    print("-" * 54)
    for mode, m in summary.items():
        print(
            f"{mode:<10} | {m['mrr']:>8.4f} | {m['precision_at_5']:>8.4f} | "
            f"{m['ndcg_at_10']:>8.4f} | {m['avg_ms']:>8.2f}"
        )


if __name__ == "__main__":
    main()
