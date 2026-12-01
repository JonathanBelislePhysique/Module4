"""Détection en temps réel avec NOTRE modèle entraîné (best.pt).

Touches : q = quitter
"""
import os

import cv2
from ultralytics import YOLO

from utils_m4 import BASE_DIR, ouvrir_camera, choisir_device, ecrire_texte

EXPERIENCE = 'base' # 'base', 'modele_s' , 'sans_preentrainement'
POIDS = os.path.join(BASE_DIR, 'runs', 'detection', EXPERIENCE, 'weights', 'best.pt')

modele = YOLO(POIDS)
print(f'Classes du modèle : {modele.names}')
device = choisir_device()

capture = ouvrir_camera(2)
if capture is None:
    raise SystemExit('Aucune caméra trouvée')

while True:
    ok, image = capture.read()
    if not ok:
        break

    resultat = modele.predict(image, conf=0.6, device=device, verbose=False)[0]
    image_annotee = resultat.plot()  # boîtes, noms et confiances dessinés par Ultralytics

    # Centre de chaque objet en coordonnées normalisées (0 à 1), indépendantes de la résolution
    for boite in resultat.boxes:
        cx, cy, l, h = boite.xywhn[0].tolist()
        x, y = int(boite.xywh[0][0]), int(boite.xywh[0][1])
        ecrire_texte(image_annotee, f'({cx:.2f}, {cy:.2f})', (x, y))

    cv2.imshow('Mon modele (q pour quitter)', image_annotee)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()
