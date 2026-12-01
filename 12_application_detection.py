"""Application PyQt6 : détection d'objets (BNC, DE9, Relais) avec YOLO ou avec notre détecteur Keras.

Live : image de la webcam en continu.   Charger une image : analyse d'un fichier.
Les boutons radio choisissent le modèle; la liste affiche chaque objet, sa confiance et sa position.
"""
import os
import sys
import importlib

import cv2
from PyQt6 import QtWidgets

from app_modele import AppModele  # à importer en premier : définit le moteur de Keras
from utils_m4 import BASE_DIR, lire_classes

EXPERIENCE = 'base'  # 'base', 'modele_s' ou 'sans_preentrainement'
POIDS_YOLO = os.path.join(BASE_DIR, 'runs', 'detection', EXPERIENCE, 'weights', 'best.pt')
FICHIER_KERAS = os.path.join(BASE_DIR, 'runs', 'keras_detection', 'centernet.keras')

# On réutilise la fonction detecter() du script 11. Son nom commence par un chiffre :
# « import 11_detection_keras » est impossible, mais importlib accepte ce nom.
detection_keras = importlib.import_module('11_detection_keras')

COULEURS = {'BNC': (60, 60, 255), 'DE9': (60, 200, 60), 'Relais': (255, 90, 60)}  # BGR


def ligne_objet(nom, confiance, x1, y1, x2, y2):
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # centre de la boîte
    return f'{nom} ({confiance:.2f}) : centre ({cx}, {cy}), boîte {x2 - x1} x {y2 - y1} px'


class AppDetection(AppModele):  # hérite de toute l'interface d'AppModele

    def __init__(self):
        super().__init__('Détection : BNC, DE9 et Relais', POIDS_YOLO, FICHIER_KERAS)
        self.noms = lire_classes(os.path.join(BASE_DIR, 'datasets', 'detection', 'data.yaml'))

    def analyser_yolo(self, resultat):  # redéfinition : détection avec Ultralytics
        image_annotee = resultat.plot()  # boîtes, noms et confiances dessinés par Ultralytics
        lignes = []
        for boite in resultat.boxes:
            nom = self.modele_yolo.names[int(boite.cls[0])]
            x1, y1, x2, y2 = map(int, boite.xyxy[0].tolist())  # coins en pixels
            lignes.append(ligne_objet(nom, float(boite.conf[0]), x1, y1, x2, y2))
        return image_annotee, lignes, f'YOLO : {len(lignes)} objet(s)'

    def analyser_keras(self, image):  # redéfinition : détection avec notre réseau Keras
        lignes = []
        for nom, confiance, x1, y1, x2, y2 in detection_keras.detecter(self.modele_keras, image, self.noms):
            couleur = COULEURS.get(nom, (0, 255, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 2)
            cv2.putText(image, f'{nom} {confiance:.2f}', (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 2)
            lignes.append(ligne_objet(nom, confiance, x1, y1, x2, y2))
        return image, lignes, f'Keras : {len(lignes)} objet(s)'


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    fenetre = AppDetection()
    fenetre.show()
    sys.exit(app.exec())
