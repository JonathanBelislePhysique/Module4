"""Fonctions utilitaires partagées par les scripts du module 4."""
import os
import sys

import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Sous Windows, le pilote DirectShow ouvre les webcams plus rapidement que le pilote par défaut
BACKEND = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY


def ouvrir_camera(index=0, largeur=640, hauteur=480):
    """Ouvre la webcam et retourne l'objet cv2.VideoCapture (ou None si échec)."""
    capture = cv2.VideoCapture(index, BACKEND)
    if not capture.isOpened():
        return None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, largeur)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, hauteur)
    return capture


def choisir_device():
    """Retourne 0 (premier GPU NVIDIA) si CUDA est disponible, sinon 'cpu'."""
    import torch  # importé ici pour que le module reste utilisable sans PyTorch
    return 0 if torch.cuda.is_available() else 'cpu'


def ecrire_texte(image, texte, position, couleur=(255, 255, 255), fond=(0, 0, 0), echelle=0.5):
    """Écrit un texte lisible (avec un rectangle de fond) sur une image OpenCV."""
    police = cv2.FONT_HERSHEY_SIMPLEX
    (l, h), base = cv2.getTextSize(texte, police, echelle, 1)
    x, y = position
    cv2.rectangle(image, (x, y - h - base), (x + l, y + base), fond, cv2.FILLED)
    cv2.putText(image, texte, (x, y), police, echelle, couleur, 1, cv2.LINE_AA)


def lister_cameras(maximum=5):
    """Retourne la liste des numéros de caméras qui s'ouvrent (0, 1, 2, ...)."""
    disponibles = []
    for index in range(maximum):
        capture = cv2.VideoCapture(index, BACKEND)
        if capture.isOpened():
            disponibles.append(index)
        capture.release()
    return disponibles


def lire_image(chemin):
    """Lit une image, même si le chemin contient des accents (cv2.imread échoue alors sous Windows)."""
    import numpy as np
    return cv2.imdecode(np.fromfile(chemin, dtype=np.uint8), cv2.IMREAD_COLOR)


def lire_classes(chemin_yaml):
    """Lit la liste des noms de classes dans un fichier data.yaml (sans dépendre de PyYAML)."""
    noms, dans_names = [], False
    with open(chemin_yaml, encoding='utf-8') as f:
        for ligne in f:
            if ligne.startswith('names:'):
                dans_names = True
            elif dans_names and ':' in ligne and ligne.startswith(' '):
                noms.append(ligne.split(':', 1)[1].strip())
    return noms
