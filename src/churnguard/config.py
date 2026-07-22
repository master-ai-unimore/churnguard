"""Configurazione del progetto: seed, percorsi e soglie in un posto solo."""

from pathlib import Path

SEED = 42

CARTELLA_PROGETTO = Path(__file__).resolve().parents[2]
PERCORSO_DATI = CARTELLA_PROGETTO / "dati_churn.csv"
PERCORSO_PUNTATORE_DVC = CARTELLA_PROGETTO / "dati_churn.csv.dvc"
PERCORSO_PARAMS = CARTELLA_PROGETTO / "params.yaml"

# Prodotti degli stadi della pipeline (dvc.yaml)
CARTELLA_DATI = CARTELLA_PROGETTO / "dati"
PERCORSO_TRAIN = CARTELLA_DATI / "train.csv"
PERCORSO_TEST = CARTELLA_DATI / "test.csv"
CARTELLA_ARTEFATTI = CARTELLA_PROGETTO / "artefatti"
PERCORSO_VERSIONE_MODELLO = CARTELLA_ARTEFATTI / "versione_modello.json"
PERCORSO_METRICHE = CARTELLA_PROGETTO / "metriche.json"

ESPERIMENTO = "churnguard"
MODELLO_REGISTRATO = "churnguard"

# Le tariffe consumer di TelcoNova non superano i 100 €/mese: oltre questa
# soglia il record è un errore di estrazione, non un cliente.
CANONE_MASSIMO = 100.0
