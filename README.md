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

1. **Créer un dépôt sur GitHub** (ex. `nlp-lab2-word2vec`), puis pousser ce projet :
   ```bash
   git remote add origin https://github.com/<VOTRE_USERNAME>/<VOTRE_REPO>.git
   git branch -M main
   git push -u origin main
   ```
2. **Ouvrir dans Google Colab** :
   - Allez sur [colab.research.google.com](https://colab.research.google.com/)
   - Onglet **GitHub** → collez l'URL de votre dépôt → sélectionnez `NLP_Lab2_Word2Vec.ipynb`
   - Ou ouvrez directement :
     `https://colab.research.google.com/github/<VOTRE_USERNAME>/<VOTRE_REPO>/blob/main/NLP_Lab2_Word2Vec.ipynb`
3. **Mettre à jour `GITHUB_REPO_URL`** dans la première cellule de code du notebook avec l'URL de votre dépôt GitHub pour que Colab clone le package `HALIMI_Mohamed_Salah_Eddine/` et le dataset `data/quran-simple.txt`.
4. **Sauvegarder vos modifications depuis Colab vers GitHub** : `File → Save a copy in GitHub`.

---

## Local Execution

```bash
pip install -r requirements.txt
python -m HALIMI_Mohamed_Salah_Eddine.main
```
