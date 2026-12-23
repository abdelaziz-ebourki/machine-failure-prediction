# Repo lli mabghax abdellah iSaybha

## Conventions (pls 7tarmohom):

- khalliw les noms dyal les variables, fonctions, fichiers... olla ayya 7aja t9eddo tsemmiwha explicites, bax ila jab allah sewelna xi 7add 3la xi ligne n3arfo n9raw deghya o manrej3oux l les definitions.

- les noms dyal les notebooks bdawhom b 0N (d'ailleurs rah b9aw ghir 3), 3la 7ssab phase lli wSalna liha ittiba3an l CRISP-DM

## Kifax tkhaddem hadxi:

1. cloni repo:
   git clone https://github.com/abdelaziz-ebourki/machine-failure-prediction

2. cd liha:
   cd machine-failure-prediction

3. Sayeb l'environnement virtuel o installi les dépendances (Python 3.11+):
   python3 -m venv .venv
   source .venv/bin/activate # Linux / macOS

   # .venv\Scripts\activate # Windows

   pip install -r requirements.txt

4. run:
   jupyter lab
   # ola
   jupyter notebook
   # b3dha helli les notebooks b tartib 0N

## Structure dyal le projet:

- raw-data/ : les données brutes (AI4I 2020) — mat9arrebx lihom this part is holly.
- src/ : le code réutilisable (configuration, data loading, feature engineering, imbalance handling, preprocessing).
- notebooks/ : les phases CRISP-DM
- data/processed/ : les splits o les variants resamplés générés par le notebook 02 (gitignored: t9der t3awed tgennerihom b re-run).
- reports/figures/ : les figures générées par les notebooks (trackés 3lax? so2alon Sa3bon).
- docs/ : le brief dyal le projet, le document de référence o le data dictionary.
- ila 9riti hadxi kamel rak naDi o makat3anix men brainrot
