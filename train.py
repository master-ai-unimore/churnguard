"""Addestramento del modello churn.

Traduzione riproducibile del notebook esplorativo (notebooks/analisi_churn.ipynb):
stessi dati, stesso modello, stesse scelte di pulizia — ma path relativi al progetto,
seed fissati e split stratificato. Due esecuzioni producono lo stesso risultato.
"""

from pathlib import Path
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

SEED = 42
CARTELLA_PROGETTO = Path(__file__).parent
PERCORSO_DATI = CARTELLA_PROGETTO / "dati_churn.csv"
PERCORSO_MODELLO = CARTELLA_PROGETTO / "modelli" / "churn_rf.pkl"


def prepara_dati(df: pd.DataFrame) -> pd.DataFrame:
    # Stesse scelte del notebook; le soglie andranno motivate e coperte da test.
    df = df.dropna()
    df = df[df["canone_mensile"] < 100]
    df["contratto_mensile"] = (df["tipo_contratto"] == "mensile").astype(int)
    df = pd.get_dummies(df, columns=["metodo_pagamento"])
    return df.drop(columns=["tipo_contratto", "id_cliente"])


def main() -> None:
    df = prepara_dati(pd.read_csv(PERCORSO_DATI))

    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )

    modello = RandomForestClassifier(
        n_estimators=340,
        max_depth=17,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1,
    )
    modello.fit(X_train, y_train)

    accuratezza = accuracy_score(y_test, modello.predict(X_test))
    print(f"accuracy: {accuratezza:.4f}")

    PERCORSO_MODELLO.parent.mkdir(exist_ok=True)
    with open(PERCORSO_MODELLO, "wb") as f:
        pickle.dump(modello, f)
    print(f"modello salvato in {PERCORSO_MODELLO.relative_to(CARTELLA_PROGETTO)}")


if __name__ == "__main__":
    main()
