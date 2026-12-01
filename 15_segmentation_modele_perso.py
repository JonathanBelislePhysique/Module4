"""Segmentation en temps réel avec NOTRE modèle entraîné.

Touches : q = quitter
"""
import os

import cv2
import numpy as np
from ultralytics import YOLO

from utils_m4 import BASE_DIR, ouvrir_camera, choisir_device, ecrire_texte

EXPERIENCE = 'sans_preentrainement' # 'base', 'modele_s' , 'sans_preentrainement'
POIDS = os.path.join(BASE_DIR, 'runs', 'segmentation', EXPERIENCE, 'weights', 'best.pt')

modele = YOLO(POIDS)
device = choisir_device()

capture = ouvrir_camera(2)
if capture is None:
    raise SystemExit('Aucune caméra trouvée')

while True:
    ok, image = capture.read()
    if not ok:
        break

    resultat = modele.predict(image, conf=0.5, device=device, verbose=False, retina_masks=True)[0]
    image_annotee = resultat.plot(boxes=False)  # masques colorés seulement

    if resultat.masks is not None:
        # masks.data : un masque binaire (0 ou 1) par objet, de la taille de l'image
        masques = resultat.masks.data.cpu().numpy()
        for masque, boite in zip(masques, resultat.boxes):
            nom = modele.names[int(boite.cls[0])]
            aire = int(masque.sum())  # nombre de pixels de l'objet
            if aire == 0:
                continue
            ys, xs = np.nonzero(masque)
            ecrire_texte(image_annotee, f'{nom} : {aire} px', (int(xs.mean()), int(ys.mean())))

    cv2.imshow('Ma segmentation (q pour quitter)', image_annotee)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()
