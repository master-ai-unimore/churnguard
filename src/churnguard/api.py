"""API di inferenza: il modello champion servito via HTTP.

L'API non sa nulla di training e pipeline: carica "models:/churnguard@champion"
dal registry all'avvio e featurizza i clienti in ingresso con la STESSA funzione
del training. Promuovere un nuovo champion (o fare rollback) non tocca questo
codice: basta riavviare il servizio.

    uv run servi     # http://127.0.0.1:8000 — documentazione interattiva su /docs
"""

from contextlib import asynccontextmanager
from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from churnguard.data import featurizza

URI_CHAMPION = "models:/churnguard@champion"
SOGLIA = 0.5

stato = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Il modello si carica una volta all'avvio, non a ogni richiesta.
    stato["modello"] = mlflow.sklearn.load_model(URI_CHAMPION)
    yield
    stato.clear()


app = FastAPI(title="ChurnGuard", lifespan=lifespan)


class Cliente(BaseModel):
    """Un cliente nel formato grezzo, identico allo schema dei dati."""

    eta: float = Field(ge=18, le=90)
    mesi_contratto: int = Field(ge=1)
    tipo_contratto: Literal["mensile", "annuale", "biennale"]
    canone_mensile: float = Field(gt=0)
    servizio_fibra: Literal[0, 1]
    num_reclami: int = Field(ge=0)
    ritardi_pagamento: int = Field(ge=0)
    metodo_pagamento: Literal[
        "bonifico", "carta di credito", "bollettino postale", "addebito SEPA"
    ]
    minuti_mensili: float = Field(ge=0)


class Predizione(BaseModel):
    churn_previsto: bool
    probabilita_churn: float


@app.get("/salute")
def salute() -> dict:
    return {"stato": "ok", "modello": URI_CHAMPION}


@app.post("/predizioni")
def predici(cliente: Cliente) -> Predizione:
    X = featurizza(pd.DataFrame([cliente.model_dump()]))
    probabilita = float(stato["modello"].predict_proba(X)[0, 1])
    return Predizione(
        churn_previsto=probabilita >= SOGLIA,
        probabilita_churn=round(probabilita, 4),
    )


def main() -> None:
    import uvicorn

    uvicorn.run("churnguard.api:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
