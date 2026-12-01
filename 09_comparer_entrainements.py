"""Compare les expériences d'entraînement à partir des fichiers results.csv d'Ultralytics."""
import csv
import os

import matplotlib.pyplot as plt

from utils_m4 import BASE_DIR

TACHE = 'segmentation'   # 'detection' ou 'segmentation'
DOSSIER_RESULTATS = os.path.join(BASE_DIR, 'runs', TACHE)
SUFFIXE = '(B)' if TACHE == 'detection' else '(M)'  # B = boîtes, M = masques


def lire_resultats(chemin_csv):
    """Retourne un dictionnaire {nom_colonne: [valeurs par époque]}."""
    with open(chemin_csv, newline='') as f:
        lignes = list(csv.DictReader(f))
    colonnes = {}
    for ligne in lignes:
        for cle, valeur in ligne.items():
            colonnes.setdefault(cle.strip(), []).append(float(valeur))
    return colonnes


experiences = {}
for nom in sorted(os.listdir(DOSSIER_RESULTATS)):
    chemin = os.path.join(DOSSIER_RESULTATS, nom, 'results.csv')
    if os.path.exists(chemin):
        experiences[nom] = lire_resultats(chemin)

if not experiences:
    raise SystemExit(f'Aucun results.csv trouvé dans {DOSSIER_RESULTATS}')

# ----- Tableau récapitulatif -----
print(f"{'Expérience':22s} {'Époques':>7s} {'Précision':>9s} {'Rappel':>7s} {'mAP50':>7s} {'mAP50-95':>9s} {'Temps':>8s}")
for nom, r in experiences.items():
    m = r[f'metrics/mAP50-95{SUFFIXE}']
    i = m.index(max(m))  # meilleure époque
    temps = r.get('time', [0])[-1]
    print(f"{nom:22s} {len(m):7d} {r[f'metrics/precision{SUFFIXE}'][i]:9.3f} "
          f"{r[f'metrics/recall{SUFFIXE}'][i]:7.3f} {r[f'metrics/mAP50{SUFFIXE}'][i]:7.3f} "
          f"{m[i]:9.3f} {temps / 60:7.1f}m")

# ----- Graphiques -----
perte = 'box_loss' if TACHE == 'detection' else 'seg_loss'
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
for nom, r in experiences.items():
    ax1.plot(r['epoch'], r[f'metrics/mAP50-95{SUFFIXE}'], label=nom)
    ax2.plot(r['epoch'], r[f'train/{perte}'], label=nom)
    ax3.plot(r['epoch'], r[f'val/{perte}'], label=nom)
ax1.set_title('mAP50-95 (validation) : plus haut = meilleur')
ax2.set_title(f'Perte {perte} (entraînement)')
ax3.set_title(f'Perte {perte} (validation)')
for ax in (ax1, ax2, ax3):
    ax.set_xlabel('Époque')
    ax.grid(True, alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER_RESULTATS, 'comparaison.png'), dpi=120)
plt.show()
