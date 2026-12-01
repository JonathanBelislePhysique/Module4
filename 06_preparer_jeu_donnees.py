"""Prépare un export Label Studio « YOLO with Images » pour l'entraînement avec Ultralytics.

- décompresse l'export (fichier .zip) s'il y a lieu;
- sépare les images en deux groupes : entraînement (train) et validation (val);
- crée le fichier data.yaml qui décrit le jeu de données.

Structure obtenue :
    datasets/<NOM_JEU>/
        data.yaml
        images/train/*.jpg   labels/train/*.txt
        images/val/*.jpg     labels/val/*.txt
"""
import os
import random
import shutil
import zipfile
from collections import Counter

from utils_m4 import BASE_DIR

# ----- Paramètres à modifier -----
CHEMIN_EXPORT = os.path.join(BASE_DIR, 'exports', 'project-3-at-2026-11-23-20-45-8a675e97.zip')  # .zip ou dossier décompressé
NOM_JEU = 'detection'          # 'detection' ou 'segmentation'
PROPORTION_VALIDATION = 0.2    # 20 % des images servent à la validation
GERME = 42                     # même germe = même séparation à chaque exécution
# ---------------------------------

EXTENSIONS_IMAGES = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
DOSSIER_SORTIE = os.path.join(BASE_DIR, 'datasets', NOM_JEU)


def decompresser(chemin):
    """Décompresse le .zip à côté de lui et retourne le dossier obtenu."""
    if os.path.isdir(chemin):
        return chemin
    dossier = os.path.splitext(chemin)[0]
    with zipfile.ZipFile(chemin) as z:
        z.extractall(dossier)
    return dossier


def trouver(dossier, nom):
    """Trouve le fichier ou dossier `nom` le moins profond dans l'arborescence."""
    trouves = []
    for racine, dossiers, fichiers in os.walk(dossier):
        if nom in dossiers or nom in fichiers:
            trouves.append(os.path.join(racine, nom))
    if not trouves:
        raise FileNotFoundError(f'{nom} introuvable dans {dossier}')
    return min(trouves, key=lambda c: c.count(os.sep))


def lire_classes(chemin_classes):
    with open(chemin_classes, encoding='utf-8') as f:
        return [ligne.strip() for ligne in f if ligne.strip()]


def main():
    dossier_export = decompresser(CHEMIN_EXPORT)
    classes = lire_classes(trouver(dossier_export, 'classes.txt'))
    dossier_images = trouver(dossier_export, 'images')
    dossier_labels = trouver(dossier_export, 'labels')
    print(f'Classes : {classes}')

    images = sorted(f for f in os.listdir(dossier_images) if f.lower().endswith(EXTENSIONS_IMAGES))
    random.Random(GERME).shuffle(images)
    nb_val = max(1, round(len(images) * PROPORTION_VALIDATION))
    groupes = {'val': images[:nb_val], 'train': images[nb_val:]}

    # On repart d'un dossier vide pour éviter de mélanger d'anciennes données
    if os.path.exists(DOSSIER_SORTIE):
        shutil.rmtree(DOSSIER_SORTIE)

    compte_objets = Counter()
    nb_polygones = nb_boites = nb_sans_objet = 0
    for groupe, fichiers in groupes.items():
        os.makedirs(os.path.join(DOSSIER_SORTIE, 'images', groupe))
        os.makedirs(os.path.join(DOSSIER_SORTIE, 'labels', groupe))
        for fichier in fichiers:
            nom = os.path.splitext(fichier)[0]
            shutil.copy(os.path.join(dossier_images, fichier),
                        os.path.join(DOSSIER_SORTIE, 'images', groupe, fichier))

            source = os.path.join(dossier_labels, nom + '.txt')
            cible = os.path.join(DOSSIER_SORTIE, 'labels', groupe, nom + '.txt')
            if os.path.exists(source):
                shutil.copy(source, cible)
                with open(source) as f:
                    lignes = [l.split() for l in f if l.strip()]
            else:
                open(cible, 'w').close()  # image sans objet (« arrière-plan »)
                lignes = []

            if not lignes:
                nb_sans_objet += 1
            for valeurs in lignes:
                compte_objets[classes[int(valeurs[0])]] += 1
                if len(valeurs) == 5:   # classe x_centre y_centre largeur hauteur
                    nb_boites += 1
                else:                   # classe x1 y1 x2 y2 x3 y3 ...
                    nb_polygones += 1

    # data.yaml : chemin ABSOLU pour ne pas dépendre du dossier de travail
    with open(os.path.join(DOSSIER_SORTIE, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write(f"path: {os.path.abspath(DOSSIER_SORTIE).replace(os.sep, '/')}\n")
        f.write('train: images/train\n')
        f.write('val: images/val\n')
        f.write('names:\n')
        for i, nom in enumerate(classes):
            f.write(f'  {i}: {nom}\n')

    print(f"Images : {len(groupes['train'])} entraînement, {len(groupes['val'])} validation")
    print(f'Objets par classe : {dict(compte_objets)}')
    print(f'Boîtes : {nb_boites}   Polygones : {nb_polygones}   Images sans objet : {nb_sans_objet}')
    if NOM_JEU == 'segmentation' and nb_boites > 0:
        print('ATTENTION : des boîtes ont été trouvées dans un jeu de segmentation.')
    print(f"Jeu de données prêt : {os.path.join(DOSSIER_SORTIE, 'data.yaml')}")


if __name__ == '__main__':
    main()
