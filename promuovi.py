"""Model Registry: elenca le versioni registrate e promuove il champion.

    uv run promuovi.py          # elenca le versioni e chi è il champion
    uv run promuovi.py 2        # promuove la versione 2 a @champion

Il codice che serve le predizioni carica sempre "models:/churnguard@champion":
promuovere una nuova versione — o tornare di corsa alla precedente — è un cambio
di alias nel registry, non un deploy.
"""

import argparse

from mlflow import MlflowClient

MODELLO = "churnguard"
ALIAS = "champion"


def main() -> None:
    ap = argparse.ArgumentParser(description="Elenca o promuove le versioni del modello")
    ap.add_argument("versione", nargs="?", type=int,
                    help="versione da promuovere a champion (ometti per elencare)")
    args = ap.parse_args()

    client = MlflowClient()

    if args.versione is not None:
        client.set_registered_model_alias(MODELLO, ALIAS, str(args.versione))
        print(f"'{MODELLO}' v{args.versione} promossa a @{ALIAS}")
        return

    try:
        champion = client.get_model_version_by_alias(MODELLO, ALIAS).version
    except Exception:
        champion = None

    versioni = client.search_model_versions(f"name='{MODELLO}'")
    if not versioni:
        print(f"Nessuna versione registrata per '{MODELLO}': lancia prima train.py")
        return
    for mv in sorted(versioni, key=lambda v: int(v.version)):
        metriche = client.get_run(mv.run_id).data.metrics
        marcatore = "  ← @champion" if mv.version == champion else ""
        print(f"v{mv.version}  accuracy={metriche.get('accuracy', float('nan')):.4f}"
              f"  run={mv.run_id[:8]}{marcatore}")


if __name__ == "__main__":
    main()
