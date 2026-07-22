"""Quality gate della CI: la metrica chiave non deve peggiorare.

Confronta metriche.json della branch corrente con quello di un ref git di
riferimento (default: origin/main). Se la recall peggiora oltre la tolleranza,
esce con errore e la PR diventa rossa: il numero non si discute a voce, si
discute nella PR.

    uv run gate               # confronta con origin/main
    uv run gate pillola-10    # confronta con un tag/ref qualunque

La pipeline è deterministica (seed fissati), quindi la tolleranza può essere
quasi zero; con un training stocastico andrebbe allargata.
"""

import argparse
import json
import subprocess
import sys

from churnguard.config import CARTELLA_PROGETTO, PERCORSO_METRICHE

METRICA_CHIAVE = "recall"
TOLLERANZA = 0.001


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate CI sulle metriche")
    ap.add_argument("riferimento", nargs="?", default="origin/main")
    args = ap.parse_args()

    attuali = json.loads(PERCORSO_METRICHE.read_text())
    try:
        base = json.loads(
            subprocess.check_output(
                ["git", "show", f"{args.riferimento}:metriche.json"],
                cwd=CARTELLA_PROGETTO,
                text=True,
                stderr=subprocess.DEVNULL,
            )
        )
    except subprocess.CalledProcessError:
        print(f"nessun metriche.json su '{args.riferimento}': gate saltato")
        return

    delta = attuali[METRICA_CHIAVE] - base[METRICA_CHIAVE]
    print(
        f"{METRICA_CHIAVE}: {base[METRICA_CHIAVE]:.4f} -> "
        f"{attuali[METRICA_CHIAVE]:.4f} (delta {delta:+.4f})"
    )
    if delta < -TOLLERANZA:
        print(f"GATE FALLITO: {METRICA_CHIAVE} peggiora oltre la tolleranza ({TOLLERANZA})")
        sys.exit(1)
    print("gate superato")


if __name__ == "__main__":
    main()
