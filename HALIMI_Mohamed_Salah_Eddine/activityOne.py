"""
Activity I: Training Word2Vec on Quranic Texts
NLP Lab N° 2 - "Word2Vec for Arabic and Quranic Text Processing"

Tasks covered:
- Task 1: Loading the Quranic Dataset (Tanzil)
- Task 2: Arabic Text Preprocessing (Tashkeel removal, normalization, tokenization)
- Task 3: Training CBOW (sg=0) and Skip-gram (sg=1) Models
- Task 4: Exploring Word Embeddings
- Task 5: Comparing CBOW and Skip-gram (including vector_size 50, 100, 200)
"""

from __future__ import annotations

import os
import re
import urllib.request
from collections import Counter
from typing import Dict, List, Tuple

import pandas as pd
from gensim.models import Word2Vec

TANZIL_URL = (
    "https://tanzil.net/pub/download/index.php"
    "?quranType=simple&outType=txt-2&agree=true"
)
DEFAULT_DATA_PATH = os.path.join("data", "quran-simple.txt")


def download_quran_dataset(filepath: str = DEFAULT_DATA_PATH) -> str:
    """Download the Arabic Quranic text (simple) from Tanzil if not already present."""
    if os.path.exists(filepath):
        return filepath

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    print(f"Downloading Tanzil Quran dataset to {filepath}...")
    req = urllib.request.Request(TANZIL_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as response:
        content = response.read().decode("utf-8")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    print("Download complete.")
    return filepath


def preprocess_arabic_text(text: str) -> List[str]:
    """
    Preprocess an Arabic string:
    1. Remove Arabic diacritics (Tashkeel), Quranic annotation marks, and Tatweel.
    2. Normalize Arabic characters: أ, إ, آ, ٱ -> ا
    3. Remove punctuation and unnecessary special characters.
    4. Tokenize into words and remove empty tokens.
    """
    # 1. Remove Tashkeel (\u064B-\u065F), superscript alif (\u0670),
    #    Quranic marks (\u06D6-\u06ED), and tatweel (\u0640)
    text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", text)
    # 2. Normalize Alef forms (أ, إ, آ, ٱ -> ا)
    text = re.sub(r"[أإآٱ]", "ا", text)
    # 3. Remove punctuation and non-word characters (keep Arabic letters & spaces)
    text = re.sub(r"[^\w\s]", " ", text)
    # 4. Tokenize and remove empty tokens
    tokens = [token.strip() for token in text.split() if token.strip()]
    return tokens


def normalize_word(word: str) -> str:
    """Normalize a single Arabic word using the same preprocessing rules."""
    tokens = preprocess_arabic_text(word)
    return tokens[0] if tokens else ""


def task1_load_dataset(filepath: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Task 1: Load the Quranic dataset using Pandas and display summary statistics.

    Observed Results (Tanzil quran-simple, txt-2):
    - Total number of verses: 6236
    - Total number of raw whitespace-separated words: 78,248
    - Most frequent raw words (with diacritics): فِي (1184), اللَّهِ (940), مِن (859),
      مَا (831), الَّذِينَ (810), اللَّهُ (733), ...
    - Most frequent normalized words (after Task 2): من (2763), الله (2267), ان (1605),
      في (1185), ما (1013), لا (812), ...
    - Unique vocabulary size after preprocessing: 14,749
    """
    filepath = download_quran_dataset(filepath)
    df = pd.read_csv(
        filepath,
        sep="|",
        names=["surah", "ayah", "text"],
        comment="#",
        encoding="utf-8",
    ).dropna()

    df["surah"] = df["surah"].astype(int)
    df["ayah"] = df["ayah"].astype(int)
    df["text"] = df["text"].astype(str)

    print("=== Activity I - Task 1: Loading the Quranic Dataset ===")
    print("First 10 Quranic verses:")
    print(df.head(10).to_string(index=False))

    total_verses = len(df)
    raw_words = [w for verse in df["text"] for w in verse.split() if w.strip()]
    total_raw_words = len(raw_words)
    most_freq_raw = Counter(raw_words).most_common(10)

    print(f"\nTotal number of verses: {total_verses}")
    print(f"Total number of words (raw): {total_raw_words}")
    print("Top 10 most frequent words (raw):")
    for word, count in most_freq_raw:
        print(f"  {word}: {count}")

    return df


def task2_preprocess(df: pd.DataFrame) -> List[List[str]]:
    """
    Task 2: Apply Arabic text preprocessing to all verses.

    Answers to Task 2 Questions:
    - Why is Arabic normalization important?
      Arabic letters such as Alef have multiple orthographic forms (أ، إ، آ، ٱ).
      Without normalization, the same root/word (e.g., أصحاب vs اصحاب) would be
      treated as distinct vocabulary entries, fragmenting statistics and degrading embeddings.
    - What is the impact of removing diacritics?
      Removing Tashkeel dramatically reduces vocabulary sparsity (merging identical
      words that only differ by inflectional or Quranic vocalization marks) so Word2Vec
      receives enough occurrences per word to learn reliable contexts.
    - Can two different Arabic words become identical after normalization?
      Yes. For example, عَلِمَ ("he knew") and عِلْم ("knowledge") and عَلَم ("flag/sign")
      all collapse to علم once diacritics are removed. Similarly, جَنَّة ("paradise")
      and جِنَّة ("jinn") both collapse to جنة.
    - What information could be lost during preprocessing?
      Morphological and syntactic cues (case endings / i'rab, active vs. passive voice,
      verb vs. noun distinctions) and semantic disambiguation carried by diacritics
      and hamza placement are lost.
    """
    print("\n=== Activity I - Task 2: Arabic Text Preprocessing ===")
    df["tokens"] = df["text"].apply(preprocess_arabic_text)
    tokenized_verses = [tokens for tokens in df["tokens"] if len(tokens) > 0]

    all_tokens = [tok for verse in tokenized_verses for tok in verse]
    vocab_counter = Counter(all_tokens)

    print(f"Total verses after removing empty: {len(tokenized_verses)}")
    print(f"Total tokens after preprocessing: {len(all_tokens)}")
    print(f"Unique vocabulary size: {len(vocab_counter)}")
    print("Sample preprocessed verse (1:1):", tokenized_verses[0])
    print("Top 10 most frequent words (preprocessed):")
    for word, count in vocab_counter.most_common(10):
        print(f"  {word}: {count}")

    return tokenized_verses


def task3_train_models(
    tokenized_verses: List[List[str]],
    vector_size: int = 100,
) -> Tuple[Word2Vec, Word2Vec]:
    """
    Task 3: Train CBOW (sg=0) and Skip-gram (sg=1) Word2Vec models using Gensim.
    """
    print(f"\n=== Activity I - Task 3: Training CBOW & Skip-gram (vector_size={vector_size}) ===")
    cbow_model = Word2Vec(
        sentences=tokenized_verses,
        vector_size=vector_size,
        window=5,
        min_count=1,
        sg=0,
        workers=4,
        epochs=100,
        seed=42,
    )
    skipgram_model = Word2Vec(
        sentences=tokenized_verses,
        vector_size=vector_size,
        window=5,
        min_count=1,
        sg=1,
        workers=4,
        epochs=100,
        seed=42,
    )
    print(f"CBOW vocabulary size: {len(cbow_model.wv)}")
    print(f"Skip-gram vocabulary size: {len(skipgram_model.wv)}")
    return cbow_model, skipgram_model


def task4_explore_embeddings(
    cbow_model: Word2Vec,
    skipgram_model: Word2Vec,
) -> Dict[str, dict]:
    """
    Task 4: Explore word embeddings for: الله، صلاة، جنة، مغفرة، رحمة، علم.
    """
    print("\n=== Activity I - Task 4: Exploring Word Embeddings ===")
    target_words = ["الله", "صلاة", "جنة", "مغفرة", "رحمة", "علم"]
    results: Dict[str, dict] = {}

    for raw_word in target_words:
        word = normalize_word(raw_word)
        print(f"\n--- Word: '{raw_word}' (normalized: '{word}') ---")
        if word not in cbow_model.wv:
            print(f"  '{word}' not found in vocabulary.")
            continue

        cbow_vec = cbow_model.wv[word]
        sg_vec = skipgram_model.wv[word]
        cbow_sim = cbow_model.wv.most_similar(word, topn=5)
        sg_sim = skipgram_model.wv.most_similar(word, topn=5)

        print(f"  Vector dimensions: CBOW={cbow_vec.shape}, Skip-gram={sg_vec.shape}")
        print(f"  CBOW vector (first 5 dims): {cbow_vec[:5].round(4)}")
        print("  CBOW top 5 most similar:")
        for sim_w, score in cbow_sim:
            print(f"    {sim_w}: {score:.4f}")

        print("  Skip-gram top 5 most similar:")
        for sim_w, score in sg_sim:
            print(f"    {sim_w}: {score:.4f}")

        results[word] = {
            "cbow_shape": cbow_vec.shape,
            "cbow_similar": cbow_sim,
            "skipgram_similar": sg_sim,
        }
    return results


def task5_compare_models(
    tokenized_verses: List[List[str]],
    cbow_100: Word2Vec,
    skipgram_100: Word2Vec,
) -> Dict[int, Tuple[Word2Vec, Word2Vec]]:
    """
    Task 5: Compare CBOW vs Skip-gram and evaluate the impact of vector_size (50, 100, 200).

    Summary of findings:
    - Do both models retrieve the same similar words?
      No. While frequent core words (e.g., رحمة / مغفرة) share some neighbors,
      the exact rankings and secondary neighbors differ between CBOW and Skip-gram.
    - Which model provides more meaningful results?
      Skip-gram generally captures finer semantic relationships for rare/infrequent
      Quranic words (which are numerous when min_count=1), whereas CBOW smooths
      over context and favors frequent co-occurring terms.
    - What is the impact of vector size (50, 100, 200)?
      * 50 dims: faster training, slightly more compressed/coarser similarities.
      * 100 dims: good balance between expressiveness and generalization for a ~77k-token corpus.
      * 200 dims: higher capacity, but on a small corpus (~6,236 verses) it can overfit
        local co-occurrences and slightly reduce cosine similarity scores.
    """
    print("\n=== Activity I - Task 5: Comparing CBOW & Skip-gram (Vector Sizes 50, 100, 200) ===")
    probe_words = ["رحمة", "جنة", "علم"]
    models_by_size: Dict[int, Tuple[Word2Vec, Word2Vec]] = {100: (cbow_100, skipgram_100)}

    for vsize in (50, 200):
        cbow_m, sg_m = task3_train_models(tokenized_verses, vector_size=vsize)
        models_by_size[vsize] = (cbow_m, sg_m)

    for word in probe_words:
        print(f"\nComparison for '{word}':")
        for vsize in (50, 100, 200):
            cbow_m, sg_m = models_by_size[vsize]
            cbow_top = [f"{w}({s:.3f})" for w, s in cbow_m.wv.most_similar(word, topn=3)]
            sg_top = [f"{w}({s:.3f})" for w, s in sg_m.wv.most_similar(word, topn=3)]
            print(f"  dim={vsize:3d} | CBOW: {', '.join(cbow_top)}")
            print(f"  dim={vsize:3d} | SG  : {', '.join(sg_top)}")

    return models_by_size


def activityOne(
    filepath: str = DEFAULT_DATA_PATH,
    run_size_comparison: bool = True,
) -> Dict[str, object]:
    """
    Main entry point for Activity I: Training Word2Vec on Quranic Texts.
    Returns a dictionary containing the DataFrame, tokenized verses, and trained models.
    """
    df = task1_load_dataset(filepath)
    tokenized_verses = task2_preprocess(df)
    cbow_model, skipgram_model = task3_train_models(tokenized_verses, vector_size=100)
    exploration_results = task4_explore_embeddings(cbow_model, skipgram_model)

    size_models = None
    if run_size_comparison:
        size_models = task5_compare_models(tokenized_verses, cbow_model, skipgram_model)

    return {
        "df": df,
        "tokenized_verses": tokenized_verses,
        "cbow_model": cbow_model,
        "skipgram_model": skipgram_model,
        "exploration_results": exploration_results,
        "size_models": size_models,
    }


if __name__ == "__main__":
    activityOne()
