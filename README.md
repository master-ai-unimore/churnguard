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

> In questo progetto didattico il remote è la cartella `remote-dvc/` **dentro il
> repo stesso**: il dataset è piccolo e sintetico, e così fork e CI funzionano
> senza credenziali. In azienda il remote è S3, GCS o Azure Blob — cambia solo
> l'URL nella config — e **non** sta mai dentro git.

## Pipeline

Preparazione → addestramento → valutazione, orchestrate da DVC:

```bash
uv run dvc repro
```

Gli stadi sono dichiarati in `dvc.yaml`: **prepara** (valida i dati contro lo
schema Pandera, trasforma, fissa lo split stratificato) → **addestra** (nuova
versione registrata del modello) → **valuta** (metriche sul test set →
`metriche.json`).

DVC riesegue **solo gli stadi i cui input sono cambiati**: toccare un
iperparametro salta la preparazione dei dati; non toccare nulla non riesegue
niente; tornare a una configurazione già vista ripristina i risultati dalla
cache in meno di un secondo.

Gli iperparametri vivono in **`params.yaml`**, versionato con git: cambiare un
parametro è un commit, non un appunto. Metriche correnti e confronto con
l'ultimo commit:

```bash
uv run dvc metrics show
uv run dvc metrics diff
```

Le metriche includono l'accuracy **con la sua baseline** (la classe più
frequente), precision, recall, F1 e ROC AUC: con churn al 13%, la metrica che
conta è la recall sulla classe churn.

## Test

```bash
uv run pytest
```

Coprono lo schema dei dati (i dati sbagliati vengono respinti), le trasformazioni
di preparazione e la conformità del CSV reale allo schema.

## CI

Su ogni pull request (`.github/workflows/ci.yml`):

1. girano i **test**;
2. gira l'intera **pipeline** (`dvc pull` + `dvc repro`);
3. il **report metriche** — confronto con `main`, parametri modificati inclusi —
   arriva come commento nella PR (CML);
4. il **quality gate** boccia la PR se la recall peggiora: i numeri si discutono
   nella PR, non a voce.

Il gate si può provare in locale contro qualunque ref:

```bash
uv run gate            # confronto con origin/main
uv run gate HEAD       # confronto con l'ultimo commit
```

## Esperimenti

Ogni ri-addestramento della pipeline crea una run MLflow: parametri, metriche,
**versione dei dati** (md5 del puntatore DVC) e modello vengono registrati
automaticamente. Per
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

## Servizio di predizione

```bash
uv run servi
```

Avvia l'API su http://127.0.0.1:8000 (documentazione interattiva su `/docs`).
Il modello si carica **una volta all'avvio**, dal registry, per alias: dopo una
promozione o un rollback basta riavviare il servizio.

```bash
curl -X POST http://127.0.0.1:8000/predizioni \
  -H "Content-Type: application/json" \
  -d '{"eta": 30, "mesi_contratto": 2, "tipo_contratto": "mensile",
       "canone_mensile": 55.0, "servizio_fibra": 0, "num_reclami": 5,
       "ritardi_pagamento": 3, "metodo_pagamento": "bollettino postale",
       "minuti_mensili": 120}'
# → {"churn_previsto": true, "probabilita_churn": 0.6206}
```

L'input è validato (Pydantic rispecchia lo schema dei dati: categoria
sconosciuta o campo mancante → 422) e viene featurizzato con la **stessa
funzione del training**: niente training/serving skew.

## Container

L'immagine del servizio è **autosufficiente**: modello, codice e dipendenze
bloccate viaggiano insieme — stesso comportamento ovunque giri.

```bash
uv run mlflow artifacts download -u models:/churnguard@champion -d artefatti/champion
docker build -t churnguard .
docker run --rm -p 8000:8000 churnguard
```

Il champion viene esportato dal registry e **cotto nell'immagine alla build**:
a runtime il container non dipende da niente. In alternativa, la variabile
`CHURNGUARD_MODELLO` può puntare al registry di un tracking server condiviso:
stessa immagine, modello risolto al deploy.

Dettagli che contano:

- il layer delle dipendenze si ricostruisce solo se cambiano
  `pyproject.toml`/`uv.lock`: quando cambia solo il codice la build è veloce;
- `.dockerignore` tiene dati, tracking e storia git fuori dal contesto di build;
- l'immagine (~1.2GB) si può dimagrire parecchio per la produzione
  (es. `mlflow-skinny`): qui vince la semplicità didattica.

## Monitoraggio

Le etichette vere (chi ha *davvero* disdetto) arrivano con mesi di ritardo: in
produzione le metriche non possono fare da allarme. Le **distribuzioni dei dati
in ingresso** invece si confrontano subito:

```bash
uv run dvc pull                      # scarica anche dati_correnti.csv
uv run monitora dati_correnti.csv    # confronto con i dati di training
```

Genera `report_drift.html` (Evidently), stampa lo score di drift per colonna ed
esce con **codice 1** se la quota di colonne driftate supera la soglia (default
30%): il monitoraggio è un test che gira sui dati di produzione, pronto per
essere schedulato e agganciato all'alerting.

`dati_correnti.csv` è l'estrazione più recente dalla produzione, versionata con
DVC come i dati di training.

## Struttura

| Percorso | Contenuto |
|---|---|
| `src/churnguard/` | Il pacchetto: config, dati e schema, stadi della pipeline, promozione, API |
| `tests/` | Test di schema e trasformazioni (`uv run pytest`) |
| `dvc.yaml` + `dvc.lock` | La pipeline: stadi, dipendenze, output |
| `params.yaml` | Iperparametri, versionati con git |
| `metriche.json` | Metriche dell'ultima valutazione (confrontabili con `dvc metrics diff`) |
| `dati/`, `artefatti/` | Output intermedi della pipeline (gestiti da DVC, fuori da git) |
| `Dockerfile` + `.dockerignore` | L'immagine del servizio di predizione |
| `*.csv.dvc` | Puntatori DVC ai dataset — training e produzione (`dvc pull`) |
| `notebooks/` | Analisi esplorativa originale (solo consultazione, non è codice di produzione) |
| `pyproject.toml` + `uv.lock` | Dipendenze del progetto, bloccate |
| `mlflow.db` + `mlruns/` | Tracking + Model Registry MLflow locali (non versionati) |

## Storia del progetto

Il progetto nasce dal notebook di un collega non più in azienda: lo stato originale
del passaggio di consegne è al tag `pillola-01` (`git checkout pillola-01`).
Ogni tag `pillola-NN` è uno stato riproducibile del percorso: checkout,
`uv sync`, `uv run dvc pull`, e la demo di quella pillola si rifà identica.

## Limiti noti

- **Il modello attuale è inservibile**: recall ≈ 0.006 con i parametri storici —
  su ~150 clienti che disdicono, ne trova 1. Le versioni scelte finora
  massimizzavano un'accuracy indistinguibile dalla baseline. Serve gestire lo
  sbilanciamento delle classi (es. `class_weight`) e scegliere la soglia in base
  ai costi di business.
- Il rilascio è tutto-o-niente: nessuna strategia graduale (canary, shadow),
  nessun rollback automatico.
- Il monitoraggio si lancia a mano: nessuna schedulazione né alerting
  automatico — e l'ultimo report dice che **c'è drift in corso**.

Questi limiti verranno affrontati nelle prossime iterazioni.
