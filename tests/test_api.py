"""Test dell'API di predizione.

Richiedono un champion nel registry locale: se non c'è (es. in CI, dove il
registry parte vuoto) vengono saltati, non falliti.
"""

import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient

from churnguard.api import URI_CHAMPION, app

try:
    mlflow.sklearn.load_model(URI_CHAMPION)
    CHAMPION_DISPONIBILE = True
except Exception:
    CHAMPION_DISPONIBILE = False

pytestmark = pytest.mark.skipif(
    not CHAMPION_DISPONIBILE, reason="nessun @champion nel registry locale"
)

CLIENTE_VALIDO = {
    "eta": 45,
    "mesi_contratto": 24,
    "tipo_contratto": "mensile",
    "canone_mensile": 42.5,
    "servizio_fibra": 1,
    "num_reclami": 2,
    "ritardi_pagamento": 1,
    "metodo_pagamento": "bonifico",
    "minuti_mensili": 310,
}


def test_salute():
    with TestClient(app) as client:
        r = client.get("/salute")
    assert r.status_code == 200
    assert r.json()["stato"] == "ok"


def test_predizione_valida():
    with TestClient(app) as client:
        r = client.post("/predizioni", json=CLIENTE_VALIDO)
    assert r.status_code == 200
    corpo = r.json()
    assert 0.0 <= corpo["probabilita_churn"] <= 1.0
    assert isinstance(corpo["churn_previsto"], bool)


def test_input_invalido_respinto():
    with TestClient(app) as client:
        r = client.post(
            "/predizioni", json={**CLIENTE_VALIDO, "tipo_contratto": "settimanale"}
        )
    assert r.status_code == 422


def test_campo_mancante_respinto():
    cliente = dict(CLIENTE_VALIDO)
    del cliente["canone_mensile"]
    with TestClient(app) as client:
        r = client.post("/predizioni", json=cliente)
    assert r.status_code == 422
