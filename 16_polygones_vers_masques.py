"""Convertit les polygones (format YOLO) en masques PNG avec OpenCV.

Un masque est une image en niveaux de gris de la même taille que l'image d'origine :
    0 = arrière-plan,  1 = classe 0,  2 = classe 1,  ...
C'est le format attendu par la plupart des réseaux de segmentation sémantique
(par exemple un U-Net entraîné avec TensorFlow).
"""
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

from utils_m4 import BASE_DIR

DOSSIER_JEU = os.path.join(BASE_DIR, 'datasets', 'segmentation')
COULEURS = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25],
                     [0, 130, 200], [245, 130, 48]], dtype=np.uint8)  # RVB par valeur de masque


def lire_polygones(chemin_label, largeur, hauteur):
    """Lit un fichier YOLO et retourne une liste de (classe, points en pixels)."""
    polygones = []
    if not os.path.exists(chemin_label):
        return polygones
    with open(chemin_label) as f:
        for ligne in f:
            valeurs = ligne.split()
            if len(valeurs) < 7:  # au moins 3 points (sinon c'est une boîte ou une ligne vide)
                continue
            classe = int(valeurs[0])
            points = np.array(valeurs[1:], dtype=np.float32).reshape(-1, 2)  # [[x1, y1], [x2, y2], ...]
            points *= (largeur, hauteur)                                     # normalisé -> pixels
            polygones.append((classe, np.round(points).astype(np.int32)))
    return polygones


def polygones_vers_masque(polygones, largeur, hauteur):
    """Remplit chaque polygone avec la valeur (classe + 1)."""
    masque = np.zeros((hauteur, largeur), dtype=np.uint8)
    for classe, points in polygones:
        cv2.fillPoly(masque, [points], color=classe + 1)
    return masque


def superposer(image_bgr, masque, alpha=0.5):
    """Image RVB avec le masque coloré par-dessus (pour visualiser)."""
    image_rvb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    couleur = COULEURS[masque % len(COULEURS)]
    melange = cv2.addWeighted(image_rvb, 1 - alpha, couleur, alpha, 0)
    return np.where(masque[..., None] > 0, melange, image_rvb)


def main():
    exemple = None
    for groupe in ('train', 'val'):
        dossier_images = os.path.join(DOSSIER_JEU, 'images', groupe)
        dossier_masques = os.path.join(DOSSIER_JEU, 'masks', groupe)
        os.makedirs(dossier_masques, exist_ok=True)

        for fichier in sorted(os.listdir(dossier_images)):
            nom = os.path.splitext(fichier)[0]
            image = cv2.imread(os.path.join(dossier_images, fichier))
            hauteur, largeur = image.shape[:2]

            polygones = lire_polygones(os.path.join(DOSSIER_JEU, 'labels', groupe, nom + '.txt'),
                                       largeur, hauteur)
            masque = polygones_vers_masque(polygones, largeur, hauteur)
            cv2.imwrite(os.path.join(dossier_masques, nom + '.png'), masque)  # PNG : sans perte!

            if exemple is None and polygones:
                exemple = (image, masque)
        print(f'{groupe} : {len(os.listdir(dossier_masques))} masques créés')

    if exemple is not None:
        image, masque = exemple
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Image')
        axes[1].imshow(masque, cmap='viridis', interpolation='nearest')
        axes[1].set_title(f'Masque (valeurs : {np.unique(masque).tolist()})')
        axes[2].imshow(superposer(image, masque))
        axes[2].set_title('Superposition')
        for ax in axes:
            ax.axis('off')
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    main()
