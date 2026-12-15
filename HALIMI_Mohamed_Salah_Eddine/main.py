"""
Main runner for NLP Lab N° 2: Word2Vec for Arabic and Quranic Text Processing
Runs Activity I, Activity II, and Activity III in order.
"""

from HALIMI_Mohamed_Salah_Eddine.activityOne import activityOne
from HALIMI_Mohamed_Salah_Eddine.activityTwo import activityTwo
from HALIMI_Mohamed_Salah_Eddine.activityThree import activityThree


def main() -> None:
    act1 = activityOne(run_size_comparison=True)
    df = act1["df"]
    cbow_model = act1["cbow_model"]
    skipgram_model = act1["skipgram_model"]

    activityTwo(cbow_model=cbow_model, skipgram_model=skipgram_model, show_plot=False)
    activityThree(df=df, cbow_model=cbow_model, skipgram_model=skipgram_model)


if __name__ == "__main__":
    main()
