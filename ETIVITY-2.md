# E-tivity 2 — La tua prima PR MLOps

## Lo scenario

Email di Federica (responsabile marketing), lunedì mattina:

> A giugno ci hanno lasciato più di 180 clienti. Il vostro modello ce ne aveva
> segnalati **2**. Con due nomi non organizzo nemmeno una telefonata, altro che
> campagna di retention. Mi dite a cosa ci serve?

Ha ragione. Guardate `metriche.json`: la recall dice tutto. Il modello è
"accurato" e inutile.

## Il compito

Migliorare sensibilmente la **recall** del modello gestendo lo sbilanciamento
delle classi (churn ≈ 13%), e aprire una pull request che superi la CI.

Vincoli:

- non toccare lo split, lo schema né i dati;
- la modifica passa da `params.yaml` (e da `src/churnguard/train.py` solo se
  necessario);
- la pipeline deve restare riproducibile: niente numeri a mano.

Suggerimento: scikit-learn ha più di un modo per dare più peso alla classe
rara. Il più semplice è un parametro del `RandomForestClassifier` — cercate
"class imbalance" nella sua documentazione.

## I passi

```bash
# 1. Clone del repo del corso (siete collaborator: niente fork)
git clone <url-repo-del-corso> && cd <nome-repo>
uv sync && uv run dvc pull

# 2. Branch di lavoro (mai su main: è protetto)
git switch -c fix/recall-<tuocognome>

# 3. La modifica, poi:
uv run dvc repro          # riesegue solo gli stadi necessari
uv run gate origin/main   # deve dire "gate superato"
uv run pytest             # devono restare verdi

# 4. Commit di params.yaml + dvc.lock + metriche.json, push del branch, PR
```

## Cosa deve contenere la descrizione della PR

1. **Cosa** hai cambiato e **perché** (2-3 frasi).
2. La lettura delle metriche prima/dopo — il report arriverà anche come
   commento della CI nella PR.
3. La risposta alla domanda difficile: **l'accuracy è scesa. Perché va bene
   così?** Scrivila come la spiegheresti a Federica, non a un data scientist.

## Come viene valutata (idoneità)

| Criterio | Requisito |
|---|---|
| CI | Verde: test superati, gate superato |
| Metriche | Recall sensibilmente migliorata (dal report CI) |
| Descrizione | Il trade-off accuracy/recall difeso con le metriche giuste, in linguaggio da business |

Tempo previsto: ~1 ora. La consegna è **il link alla PR**.
