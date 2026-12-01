"""Capture d'images avec la webcam pour construire une banque d'images à annoter.

Touches : espace = sauvegarder l'image   a = capture automatique (marche/arrêt)   q = quitter
"""
import os
import time

import cv2

from utils_m4 import BASE_DIR, ouvrir_camera, ecrire_texte

INDEX_CAMERA = 0
DOSSIER_IMAGES = os.path.join(BASE_DIR, 'banque_images')
INTERVALLE_AUTO = 1.0  # secondes entre deux captures en mode automatique

os.makedirs(DOSSIER_IMAGES, exist_ok=True)


def prochain_nom():
    """Retourne le prochain nom libre : image_0001.jpg, image_0002.jpg, ..."""
    numero = len([f for f in os.listdir(DOSSIER_IMAGES) if f.endswith('.jpg')]) + 1
    while os.path.exists(os.path.join(DOSSIER_IMAGES, f'image_{numero:04d}.jpg')):
        numero += 1
    return os.path.join(DOSSIER_IMAGES, f'image_{numero:04d}.jpg')


capture = ouvrir_camera(INDEX_CAMERA)
if capture is None:
    raise SystemExit('Aucune caméra trouvée')

mode_auto = False
derniere_capture = 0.0
while True:
    ok, image = capture.read()
    if not ok:
        break

    touche = cv2.waitKey(1) & 0xFF
    if touche == ord('q'):
        break
    if touche == ord('a'):
        mode_auto = not mode_auto

    maintenant = time.time()
    if touche == ord(' ') or (mode_auto and maintenant - derniere_capture > INTERVALLE_AUTO):
        chemin = prochain_nom()
        cv2.imwrite(chemin, image)  # on sauvegarde l'image SANS le texte affiché
        derniere_capture = maintenant
        print(f'Image sauvegardée : {chemin}')

    apercu = image.copy()
    nb = len([f for f in os.listdir(DOSSIER_IMAGES) if f.endswith('.jpg')])
    ecrire_texte(apercu, f'Images : {nb}   Auto : {"OUI" if mode_auto else "non"}', (10, 20))
    cv2.imshow('Capture (espace = photo, a = auto, q = quitter)', apercu)

capture.release()
cv2.destroyAllWindows()
