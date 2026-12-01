"""Détection en temps réel avec la webcam : affiche les coordonnées des objets détectés.

Touches : q = quitter
"""
import time

import cv2
from ultralytics import YOLO

from utils_m4 import ouvrir_camera, choisir_device, ecrire_texte

INDEX_CAMERA = 0
CLASSES = None #[0, 67]   # 0 = 'person', 67 = 'cell phone' (None = toutes les classes)
#{0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'}
CONFIANCE_MIN = 0.5

COULEURS = {0: (255, 128, 0), 67: (0, 200, 255)}  # couleur BGR par classe

modele = YOLO('yolo26l.pt')
device = choisir_device()
print(f'Inférence sur : {device}')

capture = ouvrir_camera(INDEX_CAMERA)
if capture is None:
    raise SystemExit('Aucune caméra trouvée')

t_precedent = time.perf_counter()
while True:
    ok, image = capture.read()
    if not ok:
        break

    resultat = modele.predict(image, classes=CLASSES, conf=CONFIANCE_MIN, device=device, verbose=False)[0]

    for i, boite in enumerate(resultat.boxes):
        classe = int(boite.cls[0])
        nom = modele.names[classe]
        confiance = float(boite.conf[0])
        x1, y1, x2, y2 = map(int, boite.xyxy[0].tolist())  # coins en pixels
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2               # centre de la boîte
        couleur = COULEURS.get(classe, (0, 255, 0))

        # Boîte, centre et étiquette
        cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 2)
        cv2.circle(image, (cx, cy), 4, couleur, cv2.FILLED)
        ecrire_texte(image, f'{nom} {confiance:.2f}', (x1, max(y1 - 5, 15)), fond=couleur)
        ecrire_texte(image, f'({cx}, {cy})', (cx + 6, cy - 6))

        # Tableau des coordonnées en haut à gauche
        ecrire_texte(image, f'{nom}: x1={x1} y1={y1} x2={x2} y2={y2} centre=({cx},{cy})',
                     (10, 45 + 20 * i))

    # Images par seconde (FPS)
    t_actuel = time.perf_counter()
    fps = 1 / (t_actuel - t_precedent)
    t_precedent = t_actuel
    ecrire_texte(image, f'FPS : {fps:.1f}   Objets : {len(resultat.boxes)}', (10, 20))

    cv2.imshow('Detection en temps reel (q pour quitter)', image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()
