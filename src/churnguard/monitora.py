"""Monitoraggio del drift: i dati di oggi somigliano ancora a quelli del training?

Il modello in produzione degrada in silenzio: le etichette vere (chi ha davvero
disdetto) arrivano con mesi di ritardo, quindi le metriche non possono fare da
allarme. Le DISTRIBUZIONI dei dati in ingresso invece si confrontano subito: se
cambiano, il terreno si sta muovendo sotto i piedi del modello.

    uv run monitora dati_correnti.csv     # scrive report_drift.html, exit 1 se drift

L'exit code rende il monitoraggio agganciabile a schedulazione e alerting: è un
test che gira sui dati di produzione.
"""

import argparse
import sys

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from churnguard.config import CARTELLA_PROGETTO, PERCORSO_DATI

PERCORSO_REPORT = CARTELLA_PROGETTO / "report_drift.html"
COLONNE_NON_FEATURE = ["id_cliente", "churn"]


def solo_feature(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in COLONNE_NON_FEATURE if c in df.columns])


def main() -> None:
    ap = argparse.ArgumentParser(description="Report di drift sui dati correnti")
    ap.add_argument("dati_correnti", help="CSV con i dati recenti di produzione")
    ap.add_argument(
        "--soglia",
        type=float,
        default=0.3,
        help="quota di colonne driftate oltre cui l'intero dataset è driftato",
    )
    args = ap.parse_args()

    riferimento = solo_feature(pd.read_csv(PERCORSO_DATI))
    correnti = solo_feature(pd.read_csv(args.dati_correnti))

    report = Report([DataDriftPreset(drift_share=args.soglia)])
    esito = report.run(reference_data=riferimento, current_data=correnti)
    esito.save_html(str(PERCORSO_REPORT))

    conteggio, quota = 0, 0.0
    for metrica in esito.dict().get("metrics", []):
        nome = str(metrica.get("metric_name", ""))
        valore = metrica.get("value")
        if "DriftedColumnsCount" in nome:
            conteggio = int(valore["count"])
            quota = float(valore["share"])
        elif "ValueDrift" in nome and "column=" in nome:
            colonna = nome.split("column=")[1].split(",")[0]
            print(f"  {colonna}: score {float(valore):.4f}")

    print(f"colonne driftate: {conteggio}/{len(riferimento.columns)} (quota {quota:.0%})")
    print(f"report: {PERCORSO_REPORT.name}")

    if quota >= args.soglia:
        print(f"DRIFT RILEVATO (quota >= {args.soglia:.0%}): il modello va riesaminato")
        sys.exit(1)
    print("nessun drift rilevante")


if __name__ == "__main__":
    main()
