"""Entraînement d'un modèle YOLO de segmentation (polygones) sur notre jeu de données."""
import os

from ultralytics import YOLO

from utils_m4 import BASE_DIR, choisir_device

DATA = os.path.join(BASE_DIR, 'datasets', 'segmentation', 'data.yaml')
DOSSIER_RESULTATS = os.path.join(BASE_DIR, 'runs', 'segmentation')

# Le suffixe -seg indique un modèle de segmentation
BASE = dict(model='yolo26n-seg.pt', epochs=100, imgsz=640, batch=16, patience=50)

EXPERIENCES = {
    'base': {},
    'peu_epoques': dict(epochs=10),
    'sans_preentrainement': dict(model='yolo26n-seg.yaml', pretrained=False, epochs=300),
    # Images réduites : les contours des masques deviennent plus grossiers
    'petite_image': dict(imgsz=320),
    'modele_s': dict(model='yolo26s-seg.pt'),
}

A_LANCER = ['sans_preentrainement'] #['base', 'modele_s', 'sans_preentrainement']


def entrainer(nom):
    parametres = {**BASE, **EXPERIENCES[nom]}
    modele = YOLO(parametres.pop('model'))
    modele.train(data=DATA, device=choisir_device(), project=DOSSIER_RESULTATS,
                 name=nom, exist_ok=True, seed=0, **parametres)

    meilleur = YOLO(os.path.join(DOSSIER_RESULTATS, nom, 'weights', 'best.pt'))
    metriques = meilleur.val(data=DATA, device=choisir_device(), plots=False,
                             project=DOSSIER_RESULTATS, name=f'{nom}_val', exist_ok=True)
    # Deux séries de métriques : boîtes (box) et masques (seg)
    print(f'{nom} : boîtes mAP50-95 = {metriques.box.map:.3f}   masques mAP50-95 = {metriques.seg.map:.3f}')


if __name__ == '__main__':  # obligatoire sous Windows
    for nom_experience in A_LANCER:
        entrainer(nom_experience)
