# NLP Lab N° 2: Word2Vec for Arabic and Quranic Text Processing

**Ecole Militaire Polytechnique (EMP) — Département Informatique**  
**Course:** Natural Language Processing (Dr. M'hamed MATAOUI)  
**Author:** HALIMI Mohamed Salah Eddine

---

## Project Structure

```text
Tp2/
├── HALIMI_Mohamed_Salah_Eddine/   # Submission root folder (scripts per activity)
│   ├── __init__.py
│   ├── activityOne.py             # Activity I: Dataset, preprocessing, CBOW & Skip-gram
│   ├── activityTwo.py             # Activity II: Similarities, analogies, PCA visualization
│   ├── activityThree.py           # Activity III: Quranic semantic search engine
│   └── main.py                    # Runs all 3 activities in order
├── data/
│   └── quran-simple.txt           # Arabic Quranic text (Tanzil, txt-2 format)
├── NLP_Lab2_Word2Vec.ipynb        # Google Colab notebook (runs all activities)
├── requirements.txt
└── README.md
```

---

## Synchronization GitHub ↔ Google Colab

1. **Dépôt GitHub** : `https://github.com/salaheddinehalimisiad-coder/nlp-lab2-word2vec`
2. **Ouvrir directement dans Google Colab** :
   - [Ouvrir `NLP_Lab2_Word2Vec.ipynb` dans Google Colab](https://colab.research.google.com/github/salaheddinehalimisiad-coder/nlp-lab2-word2vec/blob/main/NLP_Lab2_Word2Vec.ipynb)
3. **Sauvegarder vos modifications depuis Colab vers GitHub** : `File → Save a copy in GitHub`.

---

## Local Execution

```bash
pip install -r requirements.txt
python -m HALIMI_Mohamed_Salah_Eddine.main
```
