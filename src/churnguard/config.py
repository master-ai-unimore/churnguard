"""Configurazione del progetto: seed, percorsi e soglie in un posto solo."""

from pathlib import Path

SEED = 42
TEST_SIZE = 0.25

CARTELLA_PROGETTO = Path(__file__).resolve().parents[2]
PERCORSO_DATI = CARTELLA_PROGETTO / "dati_churn.csv"
PERCORSO_PUNTATORE_DVC = CARTELLA_PROGETTO / "dati_churn.csv.dvc"

ESPERIMENTO = "churnguard"
MODELLO_REGISTRATO = "churnguard"

# Le tariffe consumer di TelcoNova non superano i 100 €/mese: oltre questa
# soglia il record è un errore di estrazione, non un cliente.
CANONE_MASSIMO = 100.0
