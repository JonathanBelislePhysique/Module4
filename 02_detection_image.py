"""Détection d'objets sur une image avec un modèle YOLO déjà entraîné (jeu de données COCO)."""
import cv2
from ultralytics import YOLO
from ultralytics.utils import ASSETS

# Le fichier yolo26n.pt est téléchargé automatiquement la première fois
modele = YOLO('yolo26n.pt')

# Les 80 classes connues par le modèle (jeu de données COCO)
print(modele.names)  # {0: 'person', 1: 'bicycle', ..., 67: 'cell phone', ...}  https://cocodataset.org/#home

# Image d'exemple fournie avec Ultralytics (on peut mettre le chemin de n'importe quelle image)
chemin_image = ASSETS / 'bus.jpg'

resultats = modele.predict(chemin_image, conf=0.5)  # conf : seuil de confiance minimal
resultat = resultats[0]                             # un résultat par image

for boite in resultat.boxes:
    classe = int(boite.cls[0])
    nom = modele.names[classe]
    confiance = float(boite.conf[0])
    x1, y1, x2, y2 = boite.xyxy[0].tolist()  # coins en pixels
    print(f'{nom:12s} {confiance:.2f}  ({x1:.0f}, {y1:.0f}) -> ({x2:.0f}, {y2:.0f})')

# plot() retourne une image OpenCV (BGR) avec les boîtes dessinées
image_annotee = resultat.plot()
cv2.imshow('Detection', image_annotee)
cv2.waitKey(0)
cv2.destroyAllWindows()
