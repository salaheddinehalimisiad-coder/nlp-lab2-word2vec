"""
Activity II: Exploring Semantic Relationships Between Quranic Words
NLP Lab N° 2 - "Word2Vec for Arabic and Quranic Text Processing"

Tasks covered:
- Task 1: Computing Semantic Similarities (CBOW vs Skip-gram comparison table)
- Task 2: Discovering Similar Quranic Words (top 10 most similar)
- Task 3: Exploring Word Analogies (vector arithmetic)
- Task 4: Visualizing Quranic Word Embeddings (PCA 2D projection)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    def format_arabic(text: str) -> str:
        """Reshape and reorder Arabic text for proper matplotlib rendering."""
        return get_display(arabic_reshaper.reshape(text))

except ImportError:

    def format_arabic(text: str) -> str:
        return text


from .activityOne import activityOne, normalize_word


def task1_semantic_similarities(
    cbow_model: Word2Vec,
    skipgram_model: Word2Vec,
) -> pd.DataFrame:
    """
    Task 1: Compute cosine similarities for the 6 given word pairs.

    Answers to Task 1 Questions:
    - Which pairs have the highest similarity?
      Typically pairs that frequently appear in the same verses or parallel structures
      such as (رحمة, مغفرة), (الدنيا, الآخرة), (جنة, نار), and (صلاة, زكاة).
    - Does a high similarity necessarily mean that two words have the same meaning?
      No. Word2Vec measures distributional similarity (shared contexts), not strict
      synonymy. Two words with high cosine similarity can be co-hyponyms, thematic
      associates (صلاة / زكاة), or even antonyms.
    - Why can words with opposite meanings have relatively high similarity?
      Antonyms like (جنة, نار) or (الدنيا, الآخرة) or (الليل, النهار) appear in
      nearly identical syntactic frames and surrounding words in the Quran
      (e.g., contrasting reward and punishment, or day and night), giving them
      very similar context vectors.
    - Can two words be related without being synonyms?
      Yes: thematic/contextual relatedness (علم & كتاب, صلاة & زكاة, رحمة & مغفرة)
      places words close together in embedding space without them being synonyms.
    """
    print("\n=== Activity II - Task 1: Computing Semantic Similarities ===")
    pairs: List[Tuple[str, str]] = [
        ("رحمة", "مغفرة"),
        ("جنة", "نار"),
        ("الدنيا", "الآخرة"),
        ("علم", "كتاب"),
        ("صلاة", "زكاة"),
        ("ليل", "نهار"),
    ]

    rows = []
    for raw_w1, raw_w2 in pairs:
        w1 = normalize_word(raw_w1)
        w2 = normalize_word(raw_w2)
        in_cbow = w1 in cbow_model.wv and w2 in cbow_model.wv
        in_sg = w1 in skipgram_model.wv and w2 in skipgram_model.wv

        cbow_sim = round(float(cbow_model.wv.similarity(w1, w2)), 4) if in_cbow else None
        sg_sim = round(float(skipgram_model.wv.similarity(w1, w2)), 4) if in_sg else None

        status = "OK"
        if not in_cbow:
            missing = [w for w in (w1, w2) if w not in cbow_model.wv]
            status = f"OOV: {', '.join(missing)}"

        rows.append(
            {
                "Word 1": raw_w1,
                "Word 2": raw_w2,
                "Normalized 1": w1,
                "Normalized 2": w2,
                "CBOW Similarity": cbow_sim,
                "Skip-gram Similarity": sg_sim,
                "Status": status,
            }
        )

    # Also check definite form (الليل, النهار) since 'ليل' without 'ال' is OOV in Tanzil simple text
    w1_def, w2_def = normalize_word("الليل"), normalize_word("النهار")
    if w1_def in cbow_model.wv and w2_def in cbow_model.wv:
        rows.append(
            {
                "Word 1": "الليل (definite)",
                "Word 2": "النهار (definite)",
                "Normalized 1": w1_def,
                "Normalized 2": w2_def,
                "CBOW Similarity": round(float(cbow_model.wv.similarity(w1_def, w2_def)), 4),
                "Skip-gram Similarity": round(float(skipgram_model.wv.similarity(w1_def, w2_def)), 4),
                "Status": "OK (definite form)",
            }
        )

    comparison_df = pd.DataFrame(rows)
    print(comparison_df.to_string(index=False))
    return comparison_df


def task2_discover_similar_words(
    cbow_model: Word2Vec,
    skipgram_model: Word2Vec,
) -> Dict[str, dict]:
    """
    Task 2: Retrieve the 10 most similar words for:
    رحمة، هدى، نور، كتاب، علم، جنة، نار، إنسان
    """
    print("\n=== Activity II - Task 2: Discovering Similar Quranic Words ===")
    target_words = ["رحمة", "هدى", "نور", "كتاب", "علم", "جنة", "نار", "إنسان"]
    results: Dict[str, dict] = {}

    for raw_word in target_words:
        word = normalize_word(raw_word)
        print(f"\n--- Word: '{raw_word}' (normalized: '{word}') ---")
        if word not in cbow_model.wv:
            print(f"  '{word}' is not in vocabulary.")
            continue

        cbow_top10 = cbow_model.wv.most_similar(word, topn=10)
        sg_top10 = skipgram_model.wv.most_similar(word, topn=10)

        print("  CBOW Top 10:     ", ", ".join(f"{w} ({s:.3f})" for w, s in cbow_top10))
        print("  Skip-gram Top 10:", ", ".join(f"{w} ({s:.3f})" for w, s in sg_top10))
        results[word] = {"cbow": cbow_top10, "skipgram": sg_top10}

    return results


def _safe_analogy(
    model: Word2Vec,
    positive: List[str],
    negative: List[str],
    label: str,
    topn: int = 5,
) -> Optional[List[Tuple[str, float]]]:
    """Run vector arithmetic analogy safely after normalizing and checking vocabulary."""
    pos_norm = [normalize_word(w) for w in positive]
    neg_norm = [normalize_word(w) for w in negative]
    missing = [w for w in pos_norm + neg_norm if w not in model.wv]
    if missing:
        print(f"  [{label}] Skipped (OOV: {', '.join(missing)})")
        return None
    res = model.wv.most_similar(positive=pos_norm, negative=neg_norm, topn=topn)
    print(f"  [{label}] -> " + ", ".join(f"{w} ({s:.3f})" for w, s in res))
    return res


def task3_word_analogies(
    cbow_model: Word2Vec,
    skipgram_model: Word2Vec,
) -> Dict[str, dict]:
    """
    Task 3: Explore word analogies via vector arithmetic.
    Pairs to explore:
    - الدنيا and الآخرة
    - الليل and النهار
    - الجنة and النار
    - الإيمان and الكفر
    Plus additional proposed analogies.
    """
    print("\n=== Activity II - Task 3: Exploring Word Analogies ===")
    analogies = [
        # Required pairs combined in analogies
        ("الجنة - الدنيا + الآخرة ≈ ?", ["الجنة", "الآخرة"], ["الدنيا"]),
        ("النار - الآخرة + الدنيا ≈ ?", ["النار", "الدنيا"], ["الآخرة"]),
        ("النار - الجنة + الإيمان ≈ ?", ["النار", "الإيمان"], ["الجنة"]),
        ("الكفر - الإيمان + الجنة ≈ ?", ["الكفر", "الجنة"], ["الإيمان"]),
        ("النهار - الليل + الظلمات ≈ ?", ["النهار", "الظلمات"], ["الليل"]),
        # Additional proposed analogies
        ("المؤمنين - الإيمان + الكفر ≈ ?", ["المؤمنين", "الكفر"], ["الإيمان"]),
        ("الأرض - السماء + الشمس ≈ ?", ["الأرض", "الشمس"], ["السماء"]),
        ("رحمة - الجنة + النار ≈ ?", ["رحمة", "النار"], ["الجنة"]),
    ]

    results: Dict[str, dict] = {}
    for label, pos, neg in analogies:
        print(f"\nAnalogy: {label}")
        print("  CBOW:")
        cbow_res = _safe_analogy(cbow_model, pos, neg, "CBOW")
        print("  Skip-gram:")
        sg_res = _safe_analogy(skipgram_model, pos, neg, "Skip-gram")
        results[label] = {"cbow": cbow_res, "skipgram": sg_res}

    return results


def task4_visualize_embeddings(
    cbow_model: Word2Vec,
    save_path: str = "pca_quran_embeddings.png",
    show_plot: bool = False,
) -> Tuple[List[str], object]:
    """
    Task 4: Reduce 100D vectors to 2D using PCA for ~30 Quranic words across 4 conceptual groups.

    Answers to Task 4 Questions:
    - Are words belonging to the same conceptual group located close to each other?
      Partially yes: words from "Hereafter" (جنة، نار، حساب، عذاب) and "Faith and worship"
      (إيمان، صلاة، زكاة، تقوى) tend to cluster in overlapping or adjacent regions,
      though 2D PCA retains only a fraction of the 100D variance.
    - Does the visualization confirm the similarity results?
      Yes, pairs with high cosine similarity (e.g., رحمة/مغفرة, جنة/نار, السماء/الأرض)
      generally appear near one another in the 2D projection.
    - What are the limitations of using Word2Vec on the Quran alone?
      The Quran is a relatively small corpus (~6,236 verses, ~77k tokens) with rich
      classical Arabic morphology (prefixes/suffixes like ال، و، ب، ف). Without
      lemmatization or stemming, inflected forms split counts, and rare words
      have noisy vectors.
    - How might a larger Classical Arabic corpus improve the results?
      Training on a larger Classical Arabic corpus (Tafsir, Hadith, classical literature)
      provides far more diverse contexts for rare words, sharpens semantic boundaries,
      and improves vector arithmetic analogies.
    """
    print("\n=== Activity II - Task 4: Visualizing Quranic Word Embeddings (PCA) ===")
    conceptual_groups = {
        "Faith & Worship": [
            "ايمان", "صلاة", "زكاة", "تقوى", "الايمان", "الدين", "الاسلام", "رحمة", "مغفرة"
        ],
        "Nature & Creation": [
            "ارض", "سماء", "شمس", "قمر", "الارض", "السماء", "الشمس", "القمر", "الليل", "النهار"
        ],
        "Human Beings": [
            "انسان", "رجل", "امراة", "نفس", "الانسان", "الناس", "قلب", "قوم"
        ],
        "Hereafter": [
            "جنة", "نار", "قيامة", "حساب", "الجنة", "النار", "القيامة", "الاخرة", "عذاب"
        ],
    }

    words: List[str] = []
    word_groups: List[str] = []
    seen = set()
    for group_name, group_words in conceptual_groups.items():
        for w in group_words:
            nw = normalize_word(w)
            if nw in cbow_model.wv and nw not in seen:
                seen.add(nw)
                words.append(nw)
                word_groups.append(group_name)

    vectors = [cbow_model.wv[w] for w in words]
    pca = PCA(n_components=2)
    reduced_vectors = pca.fit_transform(vectors)

    print(f"Total words plotted: {len(words)}")
    print(f"Explained variance ratio (PC1, PC2): {pca.explained_variance_ratio_.round(4)}")

    group_colors = {
        "Faith & Worship": "#1f77b4",
        "Nature & Creation": "#2ca02c",
        "Human Beings": "#ff7f0e",
        "Hereafter": "#d62728",
    }

    plt.figure(figsize=(13, 9))
    for group_name, color in group_colors.items():
        idxs = [i for i, g in enumerate(word_groups) if g == group_name]
        if not idxs:
            continue
        plt.scatter(
            reduced_vectors[idxs, 0],
            reduced_vectors[idxs, 1],
            label=group_name,
            color=color,
            s=70,
            alpha=0.85,
        )
        for i in idxs:
            plt.annotate(
                format_arabic(words[i]),
                (reduced_vectors[i, 0], reduced_vectors[i, 1]),
                fontsize=10,
                xytext=(4, 4),
                textcoords="offset points",
            )

    plt.title("Quranic Word Embeddings - PCA (2D Projection)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"PCA plot saved to: {save_path}")
    if show_plot:
        plt.show()
    else:
        plt.close()

    return words, reduced_vectors


def activityTwo(
    cbow_model: Optional[Word2Vec] = None,
    skipgram_model: Optional[Word2Vec] = None,
    save_plot_path: str = "pca_quran_embeddings.png",
    show_plot: bool = False,
) -> Dict[str, object]:
    """
    Main entry point for Activity II: Exploring Semantic Relationships Between Quranic Words.
    If models are not passed, runs Activity I first to obtain them.
    """
    if cbow_model is None or skipgram_model is None:
        act1_res = activityOne(run_size_comparison=False)
        cbow_model = act1_res["cbow_model"]
        skipgram_model = act1_res["skipgram_model"]

    sim_df = task1_semantic_similarities(cbow_model, skipgram_model)
    similar_words = task2_discover_similar_words(cbow_model, skipgram_model)
    analogies = task3_word_analogies(cbow_model, skipgram_model)
    plotted_words, reduced_vectors = task4_visualize_embeddings(
        cbow_model, save_path=save_plot_path, show_plot=show_plot
    )

    return {
        "similarity_table": sim_df,
        "similar_words": similar_words,
        "analogies": analogies,
        "plotted_words": plotted_words,
        "reduced_vectors": reduced_vectors,
    }


if __name__ == "__main__":
    activityTwo()
