"""Addestramento del modello churn, con tracking degli esperimenti (MLflow).

Ogni esecuzione è una run tracciata: parametri, metriche, versione dei dati e
modello finiscono nel tracking locale (interfaccia web: `uv run mlflow ui`) e il
modello viene registrato nel Model Registry. Gli iperparametri si passano da
riga di comando:

    uv run train
    uv run train --n-estimators 100 --max-depth 5
"""

import argparse

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from churnguard import data
from churnguard.config import ESPERIMENTO, MODELLO_REGISTRATO, SEED, TEST_SIZE


def main() -> None:
    ap = argparse.ArgumentParser(description="Addestra il modello churn")
    ap.add_argument("--n-estimators", type=int, default=340)
    ap.add_argument("--max-depth", type=int, default=17)
    ap.add_argument("--min-samples-leaf", type=int, default=2)
    args = ap.parse_args()

    df = data.prepara_dati(data.carica_dati())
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
        mlflow.set_tag("versione_dati_md5", data.versione_dati())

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
        info = mlflow.sklearn.log_model(
            modello,
            name="modello",
            input_example=X_train.head(3),
            registered_model_name=MODELLO_REGISTRATO,
        )

        print(f"accuracy: {accuratezza:.4f}")
        print(f"registrato: '{MODELLO_REGISTRATO}' v{info.registered_model_version}")


if __name__ == "__main__":
    main()
