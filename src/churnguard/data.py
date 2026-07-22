"""Caricamento, validazione e preparazione dei dati.

I dati in ingresso vengono validati contro uno schema esplicito: un'estrazione
malformata (colonna mancante, categoria sconosciuta, valore fuori range) fallisce
subito e ad alta voce, non tre passaggi dopo dentro il modello.
"""

import pandas as pd
import pandera.pandas as pa
from pandera import Check, Column

from churnguard.config import CANONE_MASSIMO, PERCORSO_DATI, PERCORSO_PUNTATORE_DVC

CONTRATTI = ["mensile", "annuale", "biennale"]
PAGAMENTI = ["bonifico", "carta di credito", "bollettino postale", "addebito SEPA"]

SCHEMA_GREZZO = pa.DataFrameSchema(
    {
        "id_cliente": Column(str, unique=True),
        "eta": Column(float, Check.in_range(18, 90), nullable=True, coerce=True),
        "mesi_contratto": Column(int, Check.ge(1), coerce=True),
        "tipo_contratto": Column(str, Check.isin(CONTRATTI)),
        "canone_mensile": Column(float, Check.gt(0), coerce=True),
        "servizio_fibra": Column(int, Check.isin([0, 1]), coerce=True),
        "num_reclami": Column(int, Check.ge(0), coerce=True),
        "ritardi_pagamento": Column(int, Check.ge(0), coerce=True),
        "metodo_pagamento": Column(str, Check.isin(PAGAMENTI)),
        "minuti_mensili": Column(float, Check.ge(0), nullable=True, coerce=True),
        "churn": Column(int, Check.isin([0, 1]), coerce=True),
    },
    strict=True,
)


def carica_dati(percorso=PERCORSO_DATI) -> pd.DataFrame:
    return SCHEMA_GREZZO.validate(pd.read_csv(percorso))


def featurizza(df: pd.DataFrame) -> pd.DataFrame:
    """Dalle colonne grezze alle feature del modello.

    UNICA per training e serving: il training/serving skew — la stessa
    preparazione riscritta in due posti, in due modi — è uno dei bug più cari
    del ML in produzione. Le categorie sono fisse: anche una riga singola
    produce tutte le colonne dummy, nello stesso ordine del training.
    """
    df = df.copy()
    df["contratto_mensile"] = (df["tipo_contratto"] == "mensile").astype(int)
    df["metodo_pagamento"] = pd.Categorical(
        df["metodo_pagamento"], categories=sorted(PAGAMENTI)
    )
    df = pd.get_dummies(df, columns=["metodo_pagamento"])
    return df.drop(columns=["tipo_contratto"])


def prepara_dati(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna()
    df = df[df["canone_mensile"] < CANONE_MASSIMO]
    return featurizza(df).drop(columns=["id_cliente"])


def versione_dati() -> str:
    """L'md5 del dataset, letto dal puntatore DVC.

    Loggarlo nella run lega l'esperimento alla versione esatta dei dati che
    l'ha prodotto.
    """
    for riga in PERCORSO_PUNTATORE_DVC.read_text().splitlines():
        if "md5:" in riga:
            return riga.split("md5:")[1].strip()
    return "sconosciuta"
