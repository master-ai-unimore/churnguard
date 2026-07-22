"""Addestramento del modello churn, con tracking degli esperimenti (MLflow).

Ogni esecuzione è una run tracciata: parametri, metriche, versione dei dati e
modello finiscono in mlruns/ (interfaccia web: `uv run mlflow ui`). Gli
iperparametri si passano da riga di comando, così run diverse si confrontano
nella UI invece che negli appunti:

    uv run train.py                                   # parametri di default
    uv run train.py --n-estimators 100 --max-depth 5
"""

import argparse
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.25
CARTELLA_PROGETTO = Path(__file__).parent
PERCORSO_DATI = CARTELLA_PROGETTO / "dati_churn.csv"
PERCORSO_PUNTATORE_DVC = CARTELLA_PROGETTO / "dati_churn.csv.dvc"
PERCORSO_MODELLO = CARTELLA_PROGETTO / "modelli" / "churn_rf.pkl"
ESPERIMENTO = "churnguard"


def versione_dati() -> str:
    """L'md5 del dataset, letto dal puntatore DVC.

    Loggarlo nella run lega l'esperimento alla versione esatta dei dati che
    l'ha prodotto: "con quali dati era stato addestrato?" smette di essere
    una domanda senza risposta.
    """
    for riga in PERCORSO_PUNTATORE_DVC.read_text().splitlines():
        if "md5:" in riga:
            return riga.split("md5:")[1].strip()
    return "sconosciuta"


def prepara_dati(df: pd.DataFrame) -> pd.DataFrame:
    # Stesse scelte del notebook; le soglie andranno motivate e coperte da test.
    df = df.dropna()
    df = df[df["canone_mensile"] < 100]
    df["contratto_mensile"] = (df["tipo_contratto"] == "mensile").astype(int)
    df = pd.get_dummies(df, columns=["metodo_pagamento"])
    return df.drop(columns=["tipo_contratto", "id_cliente"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Addestra il modello churn")
    ap.add_argument("--n-estimators", type=int, default=340)
    ap.add_argument("--max-depth", type=int, default=17)
    ap.add_argument("--min-samples-leaf", type=int, default=2)
    args = ap.parse_args()

    df = prepara_dati(pd.read_csv(PERCORSO_DATI))
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    mlflow.set_experiment(ESPERIMENTO)
    with mlflow.start_run():
        mlflow.log_params(
            {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "min_samples_leaf": args.min_samples_leaf,
                "seed": SEED,
                "test_size": TEST_SIZE,
            }
        )
        mlflow.set_tag("versione_dati_md5", versione_dati())

        modello = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            random_state=SEED,
            n_jobs=-1,
        )
        modello.fit(X_train, y_train)

        accuratezza = accuracy_score(y_test, modello.predict(X_test))
        mlflow.log_metric("accuracy", accuratezza)
        mlflow.sklearn.log_model(modello, name="modello", input_example=X_train.head(3))

        print(f"accuracy: {accuratezza:.4f}")

    PERCORSO_MODELLO.parent.mkdir(exist_ok=True)
    with open(PERCORSO_MODELLO, "wb") as f:
        pickle.dump(modello, f)
    print(f"modello salvato in {PERCORSO_MODELLO.relative_to(CARTELLA_PROGETTO)}")


if __name__ == "__main__":
    main()
