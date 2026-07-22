"""Stadio 'addestra': dal train set a una nuova versione registrata del modello.

Gli iperparametri vivono in params.yaml, versionato con git: cambiare un
parametro è un commit, e la pipeline (`dvc repro`) riesegue solo gli stadi a
valle del cambiamento. La run MLflow resta il registro di ciò che è successo.
"""

import json

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier

from churnguard import data
from churnguard.config import (
    ESPERIMENTO,
    MODELLO_REGISTRATO,
    PERCORSO_PARAMS,
    PERCORSO_TRAIN,
    PERCORSO_VERSIONE_MODELLO,
    SEED,
)


def main() -> None:
    params = yaml.safe_load(PERCORSO_PARAMS.read_text())["addestra"]
    train = pd.read_csv(PERCORSO_TRAIN)
    X, y = train.drop(columns=["churn"]), train["churn"]

    mlflow.set_experiment(ESPERIMENTO)
    with mlflow.start_run() as run:
        mlflow.log_params({**params, "seed": SEED})
        mlflow.set_tag("versione_dati_md5", data.versione_dati())

        modello = RandomForestClassifier(**params, random_state=SEED, n_jobs=-1)
        modello.fit(X, y)

        info = mlflow.sklearn.log_model(
            modello,
            name="modello",
            input_example=X.head(3),
            registered_model_name=MODELLO_REGISTRATO,
        )

    PERCORSO_VERSIONE_MODELLO.parent.mkdir(exist_ok=True)
    PERCORSO_VERSIONE_MODELLO.write_text(
        json.dumps(
            {
                "modello": MODELLO_REGISTRATO,
                "versione": info.registered_model_version,
                "run_id": run.info.run_id,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"registrato: '{MODELLO_REGISTRATO}' v{info.registered_model_version}")


if __name__ == "__main__":
    main()
