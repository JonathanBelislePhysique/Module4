"""Entraînement d'un modèle YOLO de détection sur notre propre jeu de données.

Chaque « expérience » change un ou deux paramètres par rapport à l'expérience de base.
On compare ensuite les résultats avec 09_comparer_entrainements.py.
"""
import os

from ultralytics import YOLO

from utils_m4 import BASE_DIR, choisir_device

DATA = os.path.join(BASE_DIR, 'datasets', 'detection', 'data.yaml')
DOSSIER_RESULTATS = os.path.join(BASE_DIR, 'runs', 'detection')

# Paramètres communs à toutes les expériences
BASE = dict(model='yolo26n.pt', epochs=100, imgsz=640, batch=16, patience=30)

EXPERIENCES = {
    # Référence : modèle pré-entraîné « nano », 50 époques, images 640 px
    'base': {},
    # Moins d'époques : le modèle a-t-il eu le temps d'apprendre?
    'peu_epoques': dict(epochs=10),
    # Sans apprentissage par transfert : on part de poids aléatoires (fichier .yaml)
    'sans_preentrainement': dict(model='yolo26n.yaml', pretrained=False, epochs=300),
    # Images réduites : plus rapide, mais les petits objets sont plus difficiles à voir
    'petite_image': dict(imgsz=320),
    # Aucune augmentation de données : risque de surapprentissage
    'sans_augmentation': dict(mosaic=0.0, fliplr=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
                              translate=0.0, scale=0.0),
    # Modèle plus gros (« small ») : plus précis, mais plus lent
    'modele_s': dict(model='yolo26s.pt'),
}

# Expériences à lancer (une seule, plusieurs ou toutes : list(EXPERIENCES))
A_LANCER = ['base', 'modele_s', 'sans_preentrainement' ]


def entrainer(nom):
    parametres = {**BASE, **EXPERIENCES[nom]}
    fichier_modele = parametres.pop('model')
    modele = YOLO(fichier_modele)
    modele.train(
        data=DATA,
        device=choisir_device(),
        project=DOSSIER_RESULTATS,  # dossier des résultats
        name=nom,                   # sous-dossier de cette expérience
        exist_ok=True,              # écrase une expérience du même nom
        seed=0,                     # pour des résultats reproductibles
        **parametres,
    )
    # Évaluation finale sur les images de validation avec les meilleurs poids
    meilleur = YOLO(os.path.join(DOSSIER_RESULTATS, nom, 'weights', 'best.pt'))
    metriques = meilleur.val(data=DATA, device=choisir_device(), plots=False,
                             project=DOSSIER_RESULTATS, name=f'{nom}_val', exist_ok=True)
    print(f'{nom} : mAP50 = {metriques.box.map50:.3f}   mAP50-95 = {metriques.box.map:.3f}')


# Sous Windows, ce test est OBLIGATOIRE : l'entraînement démarre des processus
# (workers) qui réimportent ce fichier. Sans lui, l'entraînement redémarre en boucle.
if __name__ == '__main__':
    for nom_experience in A_LANCER:
        entrainer(nom_experience)
