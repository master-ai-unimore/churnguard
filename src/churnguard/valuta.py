"""Stadio 'valuta': metriche del modello appena addestrato, sul test set.

Scrive metriche.json (letto da `dvc metrics show` e `dvc metrics diff`) e
aggiunge le stesse metriche alla run MLflow del training: una sola verità,
due viste.
"""

import json

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from churnguard.config import (
    PERCORSO_METRICHE,
    PERCORSO_TEST,
    PERCORSO_VERSIONE_MODELLO,
)


def valuta(modello, X_test, y_test) -> dict[str, float]:
    """Metriche per classi sbilanciate: con churn al 13%, l'accuracy da sola mente.

    baseline_accuracy è l'accuracy del "modello" che predice sempre la classe
    più frequente: ogni metrica va letta rispetto a questo zero.
    """
    pred = modello.predict(X_test)
    prob = modello.predict_proba(X_test)[:, 1]
    metriche = {
        "accuracy": accuracy_score(y_test, pred),
        "baseline_accuracy": max(y_test.mean(), 1 - y_test.mean()),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
    }
    return {nome: float(valore) for nome, valore in metriche.items()}


def main() -> None:
    riferimento = json.loads(PERCORSO_VERSIONE_MODELLO.read_text())
    test = pd.read_csv(PERCORSO_TEST)
    X, y = test.drop(columns=["churn"]), test["churn"]

    modello = mlflow.sklearn.load_model(
        f"models:/{riferimento['modello']}/{riferimento['versione']}"
    )
    metriche = valuta(modello, X, y)

    PERCORSO_METRICHE.write_text(json.dumps(metriche, indent=2) + "\n")
    with mlflow.start_run(run_id=riferimento["run_id"]):
        mlflow.log_metrics(metriche)

    for nome, valore in metriche.items():
        print(f"{nome}: {valore:.4f}")


if __name__ == "__main__":
    main()
