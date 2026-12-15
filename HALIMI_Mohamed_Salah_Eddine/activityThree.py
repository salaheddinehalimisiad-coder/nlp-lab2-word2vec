"""
Activity III: Building a Quranic Semantic Search Engine Using Word2Vec
NLP Lab N° 2 - "Word2Vec for Arabic and Quranic Text Processing"

Tasks covered:
- Task 1: Understanding the Search Mechanism (Pipeline)
- Task 2: Representing Quranic Verses as Vectors (averaging word vectors)
- Task 3: Implementing the Semantic Search Function (cosine similarity ranking)
- Task 4: Testing the Semantic Search Engine with 6 Arabic queries (CBOW & Skip-gram)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

from .activityOne import activityOne, preprocess_arabic_text


def verse_vector(tokens: List[str], model: Word2Vec) -> np.ndarray:
    """
    Task 2: Represent a verse (or query) as the average of its in-vocabulary word vectors.
    V(d) = (1 / N) * sum(V(w_i))
    """
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    if len(vectors) == 0:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)


def build_verse_index(
    df: pd.DataFrame,
    model: Word2Vec,
) -> Dict[str, object]:
    """
    Task 2: Compute and store vectors for all Quranic verses alongside Surah & Ayah.
    Verses with no in-vocabulary tokens are flagged and excluded from search indexing.
    """
    records = []
    vectors = []
    excluded_count = 0

    for _, row in df.iterrows():
        tokens = row["tokens"] if "tokens" in row else preprocess_arabic_text(row["text"])
        in_vocab_tokens = [t for t in tokens if t in model.wv]
        if len(in_vocab_tokens) == 0:
            excluded_count += 1
            continue
        vec = verse_vector(tokens, model)
        records.append(
            {
                "surah": int(row["surah"]),
                "ayah": int(row["ayah"]),
                "text": row["text"],
                "tokens": tokens,
            }
        )
        vectors.append(vec)

    matrix = np.vstack(vectors) if vectors else np.zeros((0, model.vector_size))
    return {
        "metadata": pd.DataFrame(records),
        "vectors": matrix,
        "excluded_count": excluded_count,
    }


def semantic_search(
    query: str,
    model: Word2Vec,
    verse_index: Dict[str, object],
    top_k: int = 5,
) -> pd.DataFrame:
    """
    Task 3: Preprocess an Arabic query, compute its vector, calculate cosine similarity
    against all indexed verse vectors, and return the top_k most similar verses.
    """
    query_tokens = preprocess_arabic_text(query)
    in_vocab = [t for t in query_tokens if t in model.wv]
    if not in_vocab:
        return pd.DataFrame(columns=["surah", "ayah", "similarity", "text"])

    q_vec = verse_vector(query_tokens, model).reshape(1, -1)
    verse_matrix: np.ndarray = verse_index["vectors"]
    sims = cosine_similarity(q_vec, verse_matrix)[0]

    top_indices = np.argsort(sims)[::-1][:top_k]
    meta: pd.DataFrame = verse_index["metadata"]

    results = []
    for idx in top_indices:
        row = meta.iloc[idx]
        results.append(
            {
                "surah": int(row["surah"]),
                "ayah": int(row["ayah"]),
                "similarity": round(float(sims[idx]), 4),
                "text": row["text"],
            }
        )
    return pd.DataFrame(results)


def task4_test_search_engine(
    df: pd.DataFrame,
    cbow_model: Word2Vec,
    skipgram_model: Word2Vec,
    top_k: int = 5,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Task 4: Test the semantic search engine with the 6 required Arabic queries
    using both CBOW and Skip-gram models.
    """
    print("\n=== Activity III - Task 2 & 3: Building Verse Vector Indices ===")
    cbow_index = build_verse_index(df, cbow_model)
    sg_index = build_verse_index(df, skipgram_model)
    print(
        f"Indexed {len(cbow_index['metadata'])} verses "
        f"(excluded {cbow_index['excluded_count']} empty/OOV verses)."
    )

    queries = [
        "الصبر عند الابتلاء",
        "الرحمة والمغفرة",
        "خلق الإنسان",
        "الجنة والنار",
        "العلم والمعرفة",
        "التوحيد والإيمان",
    ]

    print("\n=== Activity III - Task 4: Testing Semantic Search Engine ===")
    all_results: Dict[str, Dict[str, pd.DataFrame]] = {}

    for query in queries:
        q_tokens = preprocess_arabic_text(query)
        in_vocab_cbow = [t for t in q_tokens if t in cbow_model.wv]
        print(f"\n{'=' * 70}")
        print(f"Query: {query} | Tokens: {q_tokens} | In-vocab: {in_vocab_cbow}")

        cbow_res = semantic_search(query, cbow_model, cbow_index, top_k=top_k)
        sg_res = semantic_search(query, skipgram_model, sg_index, top_k=top_k)

        print("\n[CBOW Top 5]")
        for _, r in cbow_res.iterrows():
            print(f"  ({r['surah']}:{r['ayah']}) [score={r['similarity']:.4f}] {r['text']}")

        print("\n[Skip-gram Top 5]")
        for _, r in sg_res.iterrows():
            print(f"  ({r['surah']}:{r['ayah']}) [score={r['similarity']:.4f}] {r['text']}")

        all_results[query] = {"cbow": cbow_res, "skipgram": sg_res}

    return all_results


def activityThree(
    df: Optional[pd.DataFrame] = None,
    cbow_model: Optional[Word2Vec] = None,
    skipgram_model: Optional[Word2Vec] = None,
    top_k: int = 5,
) -> Dict[str, object]:
    """
    Main entry point for Activity III: Quranic Semantic Search Engine.
    If df or models are not provided, runs Activity I first.
    """
    if df is None or cbow_model is None or skipgram_model is None:
        act1_res = activityOne(run_size_comparison=False)
        df = act1_res["df"]
        cbow_model = act1_res["cbow_model"]
        skipgram_model = act1_res["skipgram_model"]

    search_results = task4_test_search_engine(df, cbow_model, skipgram_model, top_k=top_k)
    return {
        "search_results": search_results,
    }


if __name__ == "__main__":
    activityThree()
