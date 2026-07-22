"""Caricamento e preparazione dei dati."""

import pandas as pd

from churnguard.config import CANONE_MASSIMO, PERCORSO_DATI, PERCORSO_PUNTATORE_DVC


def carica_dati(percorso=PERCORSO_DATI) -> pd.DataFrame:
    return pd.read_csv(percorso)


def prepara_dati(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna()
    df = df[df["canone_mensile"] < CANONE_MASSIMO].copy()
    df["contratto_mensile"] = (df["tipo_contratto"] == "mensile").astype(int)
    df = pd.get_dummies(df, columns=["metodo_pagamento"])
    return df.drop(columns=["tipo_contratto", "id_cliente"])


def versione_dati() -> str:
    """L'md5 del dataset, letto dal puntatore DVC.

    Loggarlo nella run lega l'esperimento alla versione esatta dei dati che
    l'ha prodotto.
    """
    for riga in PERCORSO_PUNTATORE_DVC.read_text().splitlines():
        if "md5:" in riga:
            return riga.split("md5:")[1].strip()
    return "sconosciuta"
