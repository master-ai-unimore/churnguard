"""Test su schema e preparazione dei dati."""

import pandas as pd
import pandera.errors
import pytest

from churnguard import data
from churnguard.config import PERCORSO_DATI


def cliente(**campi):
    """Una riga valida di default; i campi passati la modificano."""
    base = {
        "id_cliente": "C100000",
        "eta": 40.0,
        "mesi_contratto": 12,
        "tipo_contratto": "annuale",
        "canone_mensile": 30.0,
        "servizio_fibra": 1,
        "num_reclami": 0,
        "ritardi_pagamento": 0,
        "metodo_pagamento": "bonifico",
        "minuti_mensili": 300.0,
        "churn": 0,
    }
    base.update(campi)
    return base


def frame(*righe):
    return pd.DataFrame(list(righe))


# --- Schema: i dati sbagliati devono fallire subito ---


def test_schema_accetta_dati_validi():
    df = frame(cliente(), cliente(id_cliente="C100001", tipo_contratto="mensile"))
    data.SCHEMA_GREZZO.validate(df)


def test_schema_rifiuta_churn_non_binario():
    with pytest.raises(pandera.errors.SchemaError):
        data.SCHEMA_GREZZO.validate(frame(cliente(churn=2)))


def test_schema_rifiuta_contratto_sconosciuto():
    with pytest.raises(pandera.errors.SchemaError):
        data.SCHEMA_GREZZO.validate(frame(cliente(tipo_contratto="settimanale")))


def test_schema_rifiuta_colonne_mancanti():
    df = frame(cliente()).drop(columns=["churn"])
    with pytest.raises(pandera.errors.SchemaError):
        data.SCHEMA_GREZZO.validate(df)


def test_schema_rifiuta_id_duplicati():
    with pytest.raises(pandera.errors.SchemaError):
        data.SCHEMA_GREZZO.validate(frame(cliente(), cliente()))


# --- Preparazione: le trasformazioni fanno ciò che promettono ---


def test_prepara_codifica_contratto_mensile():
    df = data.prepara_dati(
        frame(
            cliente(tipo_contratto="mensile"),
            cliente(id_cliente="C100001", tipo_contratto="biennale"),
        )
    )
    assert df["contratto_mensile"].tolist() == [1, 0]


def test_prepara_scarta_canoni_anomali():
    df = data.prepara_dati(
        frame(cliente(), cliente(id_cliente="C100001", canone_mensile=250.0))
    )
    assert len(df) == 1


def test_prepara_scarta_valori_mancanti():
    df = data.prepara_dati(
        frame(cliente(), cliente(id_cliente="C100001", eta=None))
    )
    assert len(df) == 1


def test_prepara_rimuove_colonne_non_predittive():
    df = data.prepara_dati(frame(cliente()))
    assert "id_cliente" not in df.columns
    assert "tipo_contratto" not in df.columns


def test_featurizza_riga_singola_come_il_training():
    """Anti-skew: una riga singola (serving) produce le stesse colonne,
    nello stesso ordine, di un batch con tutte le categorie (training)."""
    batch = frame(
        *(
            cliente(id_cliente=f"C{i}", metodo_pagamento=mp)
            for i, mp in enumerate(data.PAGAMENTI)
        )
    )
    singola = frame(cliente())
    assert (
        data.featurizza(singola).columns.tolist()
        == data.featurizza(batch).columns.tolist()
    )


# --- Il dataset vero rispetta lo schema ---


@pytest.mark.skipif(not PERCORSO_DATI.exists(), reason="dataset non scaricato (dvc pull)")
def test_il_csv_reale_rispetta_lo_schema():
    data.carica_dati()
