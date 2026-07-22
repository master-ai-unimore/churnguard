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

## Addestramento

```bash
uv run train.py
```

Carica `dati_churn.csv`, addestra il modello e lo salva in `modelli/churn_rf.pkl`.
L'esecuzione è **riproducibile**: seed fissati e split stratificato — due run
producono la stessa accuracy, sempre.

## Struttura

| Percorso | Contenuto |
|---|---|
| `train.py` | Script di addestramento (unico entry point) |
| `dati_churn.csv` | Estrazione clienti (versionamento dati: in arrivo) |
| `notebooks/` | Analisi esplorativa originale (solo consultazione, non è codice di produzione) |
| `pyproject.toml` + `uv.lock` | Dipendenze del progetto, bloccate |
| `modelli/` | Modelli addestrati (non versionati in git) |

## Storia del progetto

Il progetto nasce dal notebook di un collega non più in azienda: lo stato originale
del passaggio di consegne è al tag `pillola-01` (`git checkout pillola-01`).

## Limiti noti

- L'unica metrica calcolata è l'accuracy, fuorviante con classi sbilanciate (churn ~13%)
- Le soglie di pulizia dati non sono motivate né coperte da test
- I dati non sono versionati, il modello non è tracciato

Questi limiti verranno affrontati nelle prossime iterazioni.
