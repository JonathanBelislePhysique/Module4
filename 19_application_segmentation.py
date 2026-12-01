"""Application PyQt6 : segmentation des pièces de monnaie avec YOLO-seg ou avec notre U-Net Keras.

Live : image de la webcam en continu.   Charger une image : analyse d'un fichier.
Les boutons radio choisissent le modèle; la liste affiche chaque pièce, sa position
(centre de gravité) et son aire en pixels, ainsi que le montant total.
"""
import os
import sys

import cv2
import numpy as np
from PyQt6 import QtWidgets

from app_modele import AppModele  # à importer en premier : définit le moteur de Keras
from utils_m4 import BASE_DIR, lire_classes

EXPERIENCE = 'base'  # 'base', 'modele_s' ou 'sans_preentrainement'
POIDS_YOLO = os.path.join(BASE_DIR, 'runs', 'segmentation', EXPERIENCE, 'weights', 'best.pt')
FICHIER_KERAS = os.path.join(BASE_DIR, 'runs', 'keras', 'unet.keras')

# Valeur de chaque pièce, pour calculer le montant total
VALEURS = {'1cent': 0.01, '25cents': 0.25, 'dollar': 1.00}
AIRE_MIN = 300  # en pixels : les petites zones isolées du U-Net sont ignorées
COULEURS = np.array([[0, 0, 0], [255, 90, 60], [60, 200, 60], [60, 60, 255]], dtype=np.uint8)  # BGR


class AppSegmentation(AppModele):  # hérite de toute l'interface d'AppModele

    def __init__(self):
        super().__init__('Segmentation : 1cent, 25cents et dollar', POIDS_YOLO, FICHIER_KERAS)
        # Classes du U-Net : 0 = fond, puis celles de data.yaml (1 = 1cent, 2 = 25cents, 3 = dollar)
        self.noms_keras = ['fond'] + lire_classes(os.path.join(BASE_DIR, 'datasets', 'segmentation', 'data.yaml'))

    def analyser_yolo(self, resultat):  # redéfinition : segmentation d'instances avec Ultralytics
        image_annotee = resultat.plot(boxes=False)  # masques colorés seulement
        lignes, total = [], 0.0
        if resultat.masks is not None:
            # masks.data : un masque binaire (0 ou 1) par objet, de la taille de l'image
            masques = resultat.masks.data.cpu().numpy()
            for masque, boite in zip(masques, resultat.boxes):
                nom = self.modele_yolo.names[int(boite.cls[0])]
                aire = int(masque.sum())  # nombre de pixels de l'objet
                if aire == 0:
                    continue
                ys, xs = np.nonzero(masque)                 # coordonnées des pixels de l'objet
                cx, cy = int(xs.mean()), int(ys.mean())     # centre de gravité
                lignes.append(f'{nom} ({float(boite.conf[0]):.2f}) : centre ({cx}, {cy}), aire {aire} px')
                total += VALEURS.get(nom, 0.0)
        return image_annotee, lignes, f'YOLO : {len(lignes)} pièce(s), total : {total:.2f} $'

    def analyser_keras(self, image):  # redéfinition : segmentation sémantique avec le U-Net
        hauteur, largeur = image.shape[:2]
        taille = self.modele_keras.input_shape[1]
        x = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (taille, taille))
        probabilites = np.asarray(self.modele_keras.predict(x[None].astype(np.float32) / 255.0, verbose=0))[0]
        masque = np.argmax(probabilites, axis=-1).astype(np.uint8)       # classe de chaque pixel
        masque = cv2.resize(masque, (largeur, hauteur), interpolation=cv2.INTER_NEAREST)

        # Le U-Net colore les pixels, mais ne sépare pas les objets : on sépare les zones
        # de chaque classe avec cv2.connectedComponentsWithStats() (une zone = une pièce)
        lignes, total = [], 0.0
        for classe in range(1, len(self.noms_keras)):
            binaire = (masque == classe).astype(np.uint8)
            nb, _, stats, centres = cv2.connectedComponentsWithStats(binaire)
            for i in range(1, nb):  # la zone 0 est l'arrière-plan de ce masque binaire
                aire = int(stats[i, cv2.CC_STAT_AREA])
                if aire < AIRE_MIN:
                    continue
                cx, cy = map(int, centres[i])
                nom = self.noms_keras[classe]
                lignes.append(f'{nom} : centre ({cx}, {cy}), aire {aire} px')
                total += VALEURS.get(nom, 0.0)

        couleur = COULEURS[masque % len(COULEURS)]
        melange = cv2.addWeighted(image, 0.5, couleur, 0.5, 0)
        image_annotee = np.where(masque[..., None] > 0, melange, image)
        return image_annotee, lignes, f'Keras : {len(lignes)} pièce(s), total : {total:.2f} $'


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    fenetre = AppSegmentation()
    fenetre.show()
    sys.exit(app.exec())
