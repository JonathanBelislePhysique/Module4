"""Prédiction avec le U-Net entraîné : sur les images de validation, puis sur la webcam.

Le modèle .keras peut être utilisé avec l'un ou l'autre moteur, peu importe celui de l'entraînement.
Touches (webcam) : q = quitter
"""
import os

MOTEUR = 'torch'  # 'torch' (venv_m4) ou 'tensorflow' (venv_tensorflow)
os.environ['KERAS_BACKEND'] = MOTEUR  # doit être défini AVANT « import keras »

import cv2
import numpy as np
import matplotlib.pyplot as plt
import keras

from utils_m4 import BASE_DIR, ouvrir_camera

DOSSIER_JEU = os.path.join(BASE_DIR, 'datasets', 'segmentation')
FICHIER_MODELE = os.path.join(BASE_DIR, 'runs', 'keras', 'unet.keras')
UTILISER_WEBCAM = True
COULEURS = np.array([[0, 0, 0], [75, 25, 230], [75, 180, 60], [25, 225, 255]], dtype=np.uint8)  # BGR

# compile=False : pour prédire, on n'a pas besoin de la fonction de perte (définie dans le script 17)
modele = keras.models.load_model(FICHIER_MODELE, compile=False)
TAILLE = modele.input_shape[1]


def predire_masque(image_bgr):
    """Retourne le masque prédit (valeurs 0..nb_classes-1) à la taille de l'image."""
    hauteur, largeur = image_bgr.shape[:2]
    x = cv2.resize(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), (TAILLE, TAILLE))
    x = x.astype(np.float32)[None] / 255.0                # ajoute la dimension du lot : (1, T, T, 3)
    probabilites = modele.predict(x, verbose=0)[0]        # (T, T, nb_classes)
    masque = np.argmax(probabilites, axis=-1).astype(np.uint8)  # classe la plus probable par pixel
    return cv2.resize(masque, (largeur, hauteur), interpolation=cv2.INTER_NEAREST)


def superposer(image_bgr, masque):
    couleur = COULEURS[masque % len(COULEURS)]
    melange = cv2.addWeighted(image_bgr, 0.5, couleur, 0.5, 0)
    return np.where(masque[..., None] > 0, melange, image_bgr)


# ----- 1. Images de validation : vérité terrain vs prédiction -----
dossier_val = os.path.join(DOSSIER_JEU, 'images', 'val')
fichiers = sorted(os.listdir(dossier_val))[:4]
fig, axes = plt.subplots(len(fichiers), 3, figsize=(12, 4 * len(fichiers)), squeeze=False)
for ligne, fichier in zip(axes, fichiers):
    image = cv2.imread(os.path.join(dossier_val, fichier))
    vrai = cv2.imread(os.path.join(DOSSIER_JEU, 'masks', 'val', os.path.splitext(fichier)[0] + '.png'),
                      cv2.IMREAD_GRAYSCALE)
    predit = predire_masque(image)
    ligne[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ligne[1].imshow(vrai, vmin=0, vmax=len(COULEURS) - 1, interpolation='nearest')
    ligne[2].imshow(predit, vmin=0, vmax=len(COULEURS) - 1, interpolation='nearest')
    for ax, titre in zip(ligne, ('Image', 'Masque réel', 'Masque prédit')):
        ax.set_title(titre)
        ax.axis('off')
plt.tight_layout()
plt.show()

# ----- 2. Webcam en temps réel -----
if UTILISER_WEBCAM:
    capture = ouvrir_camera(0)
    while capture is not None:
        ok, image = capture.read()
        if not ok:
            break
        cv2.imshow('U-Net TensorFlow (q pour quitter)', superposer(image, predire_masque(image)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    if capture is not None:
        capture.release()
    cv2.destroyAllWindows()
