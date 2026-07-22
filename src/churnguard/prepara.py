"""Stadio 'prepara' della pipeline: dal CSV grezzo ai set di train e test.

Valida i dati contro lo schema, applica le trasformazioni e fissa lo split
stratificato una volta per tutte: gli stadi a valle leggono file, non rifanno
scelte.
"""

import yaml
from sklearn.model_selection import train_test_split

from churnguard import data
from churnguard.config import (
    CARTELLA_DATI,
    PERCORSO_PARAMS,
    PERCORSO_TEST,
    PERCORSO_TRAIN,
    SEED,
)


def main() -> None:
    params = yaml.safe_load(PERCORSO_PARAMS.read_text())["prepara"]

    df = data.prepara_dati(data.carica_dati())
    train, test = train_test_split(
        df, test_size=params["test_size"], random_state=SEED, stratify=df["churn"]
    )

    CARTELLA_DATI.mkdir(exist_ok=True)
    train.to_csv(PERCORSO_TRAIN, index=False)
    test.to_csv(PERCORSO_TEST, index=False)
    print(f"train: {len(train)} righe, test: {len(test)} righe")


if __name__ == "__main__":
    main()
