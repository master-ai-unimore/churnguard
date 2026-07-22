# ChurnGuard

Predizione del churn clienti per TelcoNova: identifica i clienti a rischio disdetta
per le campagne di retention del marketing.

## Setup

Serve [uv](https://docs.astral.sh/uv/). Poi:

```bash
uv sync
```

Questo crea l'ambiente virtuale e installa le dipendenze **esattamente** alle versioni
del lockfile (`uv.lock`): stesso ambiente su ogni macchina, oggi e tra un anno.

In alternativa, con pip: `python -m venv .venv && .venv/bin/pip install -e .`
(senza lockfile: versioni non garantite).

## Dati

Il dataset non vive in git: è versionato con [DVC](https://dvc.org). Dopo il clone:

```bash
uv run dvc pull
```

scarica `dati_churn.csv` dal remote, alla versione esatta puntata da
`dati_churn.csv.dvc` — git versiona il **puntatore**, DVC il **contenuto**.

> In questo progetto didattico il remote è una cartella dentro il repository
> (`remote-dvc/`) che simula lo storage aziendale: in azienda al suo posto
> trovereste S3, GCS o Azure Blob — cambia solo l'URL nella config.

## Addestramento

```bash
uv run train.py
```

Carica `dati_churn.csv`, addestra il modello e lo salva in `modelli/churn_rf.pkl`.
L'esecuzione è **riproducibile**: seed fissati e split stratificato — due run
con gli stessi parametri producono la stessa accuracy, sempre.

Gli iperparametri si passano da riga di comando:

```bash
uv run train.py --n-estimators 100 --max-depth 5
```

## Esperimenti

Ogni esecuzione di `train.py` è una run MLflow: parametri, metriche, **versione dei
dati** (md5 del puntatore DVC) e modello vengono registrati automaticamente. Per
confrontare le run:

```bash
uv run mlflow ui
```

e aprire http://127.0.0.1:5000. Mai più `modello_finale_v3_DEFINITIVO_ok.pkl`: la
storia degli esperimenti sta nel tracking, non nei nomi dei file né nelle celle
commentate.

Il tracking è locale (`mlflow.db` + `mlruns/`, non versionati): in azienda al loro
posto c'è un tracking server condiviso dal team (MLflow self-hosted, Databricks,
SageMaker, Vertex AI…).

## Struttura

| Percorso | Contenuto |
|---|---|
| `train.py` | Script di addestramento (unico entry point) |
| `dati_churn.csv.dvc` | Puntatore DVC al dataset (il CSV si scarica con `dvc pull`) |
| `notebooks/` | Analisi esplorativa originale (solo consultazione, non è codice di produzione) |
| `pyproject.toml` + `uv.lock` | Dipendenze del progetto, bloccate |
| `modelli/` | Modelli addestrati (non versionati in git) |
| `mlflow.db` + `mlruns/` | Tracking MLflow locale (non versionato) |

## Storia del progetto

Il progetto nasce dal notebook di un collega non più in azienda: lo stato originale
del passaggio di consegne è al tag `pillola-01` (`git checkout pillola-01`).

## Limiti noti

- L'unica metrica calcolata è l'accuracy, fuorviante con classi sbilanciate (churn ~13%)
- Le soglie di pulizia dati non sono motivate né coperte da test
- Il modello "buono" vive solo in `modelli/churn_rf.pkl`: nessun registro formale
  di quale versione sia candidata alla produzione

Questi limiti verranno affrontati nelle prossime iterazioni.
