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
uv run train
```

Carica e **valida** `dati_churn.csv` (schema Pandera: un'estrazione malformata
fallisce subito), addestra il modello e lo **registra nel Model Registry** come
nuova versione di `churnguard`. L'esecuzione è **riproducibile**: seed fissati e
split stratificato — due run con gli stessi parametri producono le stesse
metriche, sempre.

In uscita: accuracy **con la sua baseline** (la classe più frequente), precision,
recall, F1 e ROC AUC. Con churn al 13%, un'accuracy dell'87% non dice nulla: la
metrica che conta qui è la recall sulla classe churn.

Gli iperparametri si passano da riga di comando:

```bash
uv run train --n-estimators 100 --max-depth 5
```

## Test

```bash
uv run pytest
```

Coprono lo schema dei dati (i dati sbagliati vengono respinti), le trasformazioni
di preparazione e la conformità del CSV reale allo schema.

## Esperimenti

Ogni esecuzione di `train` è una run MLflow: parametri, metriche, **versione dei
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

## Modello e promozione

Ogni training produce una **versione registrata** del modello `churnguard`. La
versione che serve le predizioni è quella con l'alias `@champion`:

```bash
uv run promuovi       # elenca le versioni e chi è il champion
uv run promuovi 2     # promuove la versione 2 a @champion
```

Il codice di produzione carica il modello **per nome e alias**, mai da un file:

```python
modello = mlflow.sklearn.load_model("models:/churnguard@champion")
```

Promuovere una nuova versione — o fare rollback alla precedente — è un cambio di
alias nel registry: il codice che serve le predizioni non si tocca.

## Struttura

| Percorso | Contenuto |
|---|---|
| `src/churnguard/` | Il pacchetto: config, dati (schema incluso), training, promozione |
| `tests/` | Test di schema e trasformazioni (`uv run pytest`) |
| `dati_churn.csv.dvc` | Puntatore DVC al dataset (il CSV si scarica con `dvc pull`) |
| `notebooks/` | Analisi esplorativa originale (solo consultazione, non è codice di produzione) |
| `pyproject.toml` + `uv.lock` | Dipendenze del progetto, bloccate |
| `mlflow.db` + `mlruns/` | Tracking + Model Registry MLflow locali (non versionati) |

## Storia del progetto

Il progetto nasce dal notebook di un collega non più in azienda: lo stato originale
del passaggio di consegne è al tag `pillola-01` (`git checkout pillola-01`).

## Limiti noti

- **Il modello attuale è inservibile**: recall ≈ 0.006 con i parametri storici —
  su ~150 clienti che disdicono, ne trova 1. Le versioni scelte finora
  massimizzavano un'accuracy indistinguibile dalla baseline. Serve gestire lo
  sbilanciamento delle classi (es. `class_weight`) e scegliere la soglia in base
  ai costi di business.
- Training e test si lanciano a mano: nessuna pipeline né CI che li imponga.

Questi limiti verranno affrontati nelle prossime iterazioni.
