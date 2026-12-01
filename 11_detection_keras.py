"""Détection d'objets avec Keras : un petit détecteur de type CenterNet, entraîné sur nos images.

Le même jeu de données que YOLO (datasets/detection, format YOLO) est utilisé.
Le réseau prédit, pour chaque classe, une « carte de chaleur » dont les maximums sont
les centres des objets, et pour chaque centre, la largeur et la hauteur de la boîte.

Keras 3 est multi-moteur : choisir MOTEUR = 'torch' (venv_m4, GPU) ou 'tensorflow' (venv_tensorflow).
"""
import os

MOTEUR = 'torch'  # 'torch' ou 'tensorflow'
os.environ['KERAS_BACKEND'] = MOTEUR  # doit être défini AVANT « import keras »

import cv2
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers, ops

from utils_m4 import BASE_DIR

DOSSIER_JEU = os.path.join(BASE_DIR, 'datasets', 'detection')
FICHIER_MODELE = os.path.join(BASE_DIR, 'runs', 'keras_detection', 'centernet.keras')
LARGEUR, HAUTEUR = 320, 256   # taille d'entrée du réseau (multiples de 32)
REDUCTION = 4                 # la carte de chaleur est 4 fois plus petite que l'image : 80 x 64
PREENTRAINE = True            # encodeur MobileNetV2 pré-entraîné sur ImageNet (téléchargé la 1re fois)
EPOQUES = 150
LOT = 8
REPETITIONS = 10              # chaque image est vue 10 fois par époque, avec une augmentation différente
SEUIL = 0.3                   # confiance minimale pour garder une détection
ENTRAINER = True              # False : utiliser le modèle déjà enregistré


# ---------- Données ----------
def lire_classes(chemin_yaml):
    """Lit la liste des noms de classes dans data.yaml."""
    noms, dans_names = [], False
    with open(chemin_yaml, encoding='utf-8') as f:
        for ligne in f:
            if ligne.startswith('names:'):
                dans_names = True
            elif dans_names and ':' in ligne and ligne.startswith(' '):
                noms.append(ligne.split(':', 1)[1].strip())
    return noms


def charger_groupe(groupe):
    """Retourne la liste des images (RVB, LARGEUR x HAUTEUR) et la liste de leurs boîtes.
    Chaque boîte : [classe, x_centre, y_centre, largeur, hauteur], normalisées entre 0 et 1."""
    dossier = os.path.join(DOSSIER_JEU, 'images', groupe)
    images, boites = [], []
    for fichier in sorted(os.listdir(dossier)):
        image = cv2.cvtColor(cv2.imread(os.path.join(dossier, fichier)), cv2.COLOR_BGR2RGB)
        images.append(cv2.resize(image, (LARGEUR, HAUTEUR), interpolation=cv2.INTER_AREA))
        chemin_label = os.path.join(DOSSIER_JEU, 'labels', groupe, os.path.splitext(fichier)[0] + '.txt')
        lignes = [l.split() for l in open(chemin_label)] if os.path.exists(chemin_label) else []
        boites.append(np.array([[float(v) for v in l] for l in lignes if len(l) == 5]).reshape(-1, 5))
    return images, boites


def creer_cibles(boites, nb_classes):
    """Construit la « bonne réponse » attendue du réseau pour une image :
    - une carte de chaleur par classe : une gaussienne centrée sur chaque objet (1 au centre);
    - la largeur et la hauteur de la boîte, inscrites à la case du centre;
    - un masque qui vaut 1 aux cases des centres (là où la taille doit être apprise)."""
    h, w = HAUTEUR // REDUCTION, LARGEUR // REDUCTION
    cible = np.zeros((h, w, nb_classes + 3), dtype=np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    for classe, cx, cy, bw, bh in boites:
        x, y = cx * w, cy * h                                   # centre en cases de la carte
        sx, sy = max(bw * w / 6, 0.8), max(bh * h / 6, 0.8)     # étalement selon la taille de l'objet
        gauss = np.exp(-((xs - x) ** 2 / (2 * sx ** 2) + (ys - y) ** 2 / (2 * sy ** 2)))
        c = int(classe)
        cible[..., c] = np.maximum(cible[..., c], gauss)
        ix, iy = min(int(x), w - 1), min(int(y), h - 1)
        cible[iy, ix, c] = 1.0                                  # pic exactement à 1 au centre
        cible[iy, ix, nb_classes:nb_classes + 2] = (bw, bh)
        cible[iy, ix, nb_classes + 2] = 1.0
    return cible


def augmenter(image, boites, rng):
    """Miroirs (on déplace aussi les boîtes) et variations de couleur."""
    boites = boites.copy()
    if rng.random() < 0.5:
        image = image[:, ::-1]
        boites[:, 1] = 1 - boites[:, 1]   # x_centre devient 1 - x_centre
    if rng.random() < 0.5:
        image = image[::-1]
        boites[:, 2] = 1 - boites[:, 2]   # y_centre devient 1 - y_centre
    image = image.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
    return np.clip(image, 0, 255), boites


class LotsDetection(keras.utils.PyDataset):
    """Fournit à Keras des lots (images, cibles), avec une nouvelle augmentation à chaque passage."""

    def __init__(self, images, boites, nb_classes, augmentation=True):
        super().__init__()
        self.images, self.boites, self.nb_classes = images, boites, nb_classes
        self.augmentation = augmentation
        self.rng = np.random.default_rng()
        repetitions = REPETITIONS if augmentation else 1
        self.ordre = np.arange(len(images) * repetitions) % len(images)
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.ordre) / LOT))

    def __getitem__(self, i):
        x, y = [], []
        for j in self.ordre[i * LOT:(i + 1) * LOT]:
            image, boites = self.images[j], self.boites[j]
            if self.augmentation:
                image, boites = augmenter(image, boites, self.rng)
            x.append(np.asarray(image, dtype=np.float32))
            y.append(creer_cibles(boites, self.nb_classes))
        return np.stack(x), np.stack(y)

    def on_epoch_end(self):
        if self.augmentation:
            self.rng.shuffle(self.ordre)


# ---------- Réseau ----------
def creer_detecteur(nb_classes):
    """Encodeur MobileNetV2 (pré-entraîné) + décodeur qui remonte à 1/4 de la résolution + 2 têtes."""
    entree = keras.Input((HAUTEUR, LARGEUR, 3))                  # pixels de 0 à 255
    x = layers.Rescaling(1 / 127.5, offset=-1)(entree)            # MobileNetV2 attend des valeurs de -1 à 1
    base = keras.applications.MobileNetV2(input_shape=(HAUTEUR, LARGEUR, 3), include_top=False,
                                          weights='imagenet' if PREENTRAINE else None)
    # Les BatchNormalization de MobileNetV2 ont un momentum de 0.999 : avec peu d'images, leurs statistiques
    # n'ont pas le temps de s'ajuster et le réseau échoue en validation (même problème qu'au U-Net, section 4)
    for couche in base.layers:
        if isinstance(couche, layers.BatchNormalization):
            couche.momentum = 0.9
    # Sorties intermédiaires de l'encodeur : 1/4, 1/8, 1/16 et 1/32 de la taille de l'image
    noms = ['block_3_expand_relu', 'block_6_expand_relu', 'block_13_expand_relu', 'out_relu']
    encodeur = keras.Model(base.input, [base.get_layer(n).output for n in noms], name='encodeur')
    f4, f8, f16, f32 = encodeur(x)

    # Décodeur : on agrandit et on combine avec les détails des niveaux précédents (comme le U-Net)
    x = layers.Conv2D(128, 1, activation='relu')(f32)
    for saut, filtres in ((f16, 128), (f8, 64), (f4, 64)):
        x = layers.UpSampling2D()(x)
        x = layers.Concatenate()([x, saut])
        x = layers.Conv2D(filtres, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation('relu')(x)

    # Tête 1 : carte de chaleur (une par classe), probabilité qu'un centre d'objet soit dans la case
    chaleur = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    chaleur = layers.Conv2D(nb_classes, 1, activation='sigmoid',
                            bias_initializer=keras.initializers.Constant(-2.19))(chaleur)  # départ ≈ 0,1
    # Tête 2 : largeur et hauteur de la boîte (fraction de la taille de l'image)
    taille = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    taille = layers.Conv2D(2, 1, activation='sigmoid')(taille)
    return keras.Model(entree, layers.Concatenate()([chaleur, taille]), name='detecteur')


def creer_perte(nb_classes):
    """Perte focale sur la carte de chaleur + erreur absolue sur la taille, aux centres seulement."""

    def perte(y_vrai, y_predit):
        vrai, p = y_vrai[..., :nb_classes], ops.clip(y_predit[..., :nb_classes], 1e-4, 1 - 1e-4)
        centre = ops.cast(vrai >= 0.999, 'float32')
        # Perte focale : on insiste sur les cases difficiles et on pénalise peu le voisinage des centres
        positifs = -ops.log(p) * (1 - p) ** 2 * centre
        negatifs = -ops.log(1 - p) * p ** 2 * (1 - vrai) ** 4 * (1 - centre)
        nb_objets = ops.maximum(ops.sum(centre), 1.0)
        focale = (ops.sum(positifs) + ops.sum(negatifs)) / nb_objets

        masque = y_vrai[..., nb_classes + 2:nb_classes + 3]
        ecart = ops.abs(y_predit[..., nb_classes:] - y_vrai[..., nb_classes:nb_classes + 2]) * masque
        erreur_taille = ops.sum(ecart) / ops.maximum(ops.sum(masque), 1.0)
        return focale + 5.0 * erreur_taille

    return perte


# ---------- Prédiction ----------
def detecter(modele, image_bgr, noms):
    """Retourne la liste des détections : (nom, confiance, x1, y1, x2, y2) en pixels de l'image."""
    h_img, w_img = image_bgr.shape[:2]
    x = cv2.resize(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), (LARGEUR, HAUTEUR), interpolation=cv2.INTER_AREA)
    sortie = np.asarray(modele.predict(x[None].astype(np.float32), verbose=0))[0]
    chaleur, taille = sortie[..., :len(noms)], sortie[..., len(noms):]
    h, w = chaleur.shape[:2]
    detections = []
    for c, nom in enumerate(noms):
        carte = np.ascontiguousarray(chaleur[..., c])
        # Un centre = un maximum local de la carte (plus grand que ses 8 voisins) au-dessus du seuil
        maximums = cv2.dilate(carte, np.ones((3, 3), np.uint8))
        for y, x in zip(*np.nonzero((carte == maximums) & (carte > SEUIL))):
            bw, bh = taille[y, x]
            cx, cy = (x + 0.5) / w, (y + 0.5) / h
            detections.append((nom, float(carte[y, x]),
                               int((cx - bw / 2) * w_img), int((cy - bh / 2) * h_img),
                               int((cx + bw / 2) * w_img), int((cy + bh / 2) * h_img)))
    return sorted(detections, key=lambda d: -d[1])


def iou(a, b):
    """Intersection sur union de deux boîtes (x1, y1, x2, y2)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def evaluer(modele, noms):
    """Précision et rappel sur les images de validation (une détection est bonne si IoU >= 0,5)."""
    dossier = os.path.join(DOSSIER_JEU, 'images', 'val')
    vp = fp = nb_vrais = 0
    for fichier in sorted(os.listdir(dossier)):
        image = cv2.imread(os.path.join(dossier, fichier))
        h, w = image.shape[:2]
        vrais = []
        for l in open(os.path.join(DOSSIER_JEU, 'labels', 'val', os.path.splitext(fichier)[0] + '.txt')):
            c, cx, cy, bw, bh = map(float, l.split())
            vrais.append((noms[int(c)], (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        nb_vrais += len(vrais)
        for nom, conf, *boite in detecter(modele, image, noms):
            candidats = [v for v in vrais if v[0] == nom and iou(boite, v[1:]) >= 0.5]
            if candidats:
                vp += 1
                vrais.remove(candidats[0])   # un objet ne peut être trouvé qu'une fois
            else:
                fp += 1
    precision = vp / max(vp + fp, 1)
    rappel = vp / max(nb_vrais, 1)
    print(f'Validation : précision = {precision:.3f}   rappel = {rappel:.3f}   ({vp} trouvés sur {nb_vrais})')


def afficher_predictions(modele, noms, nb_images=4):
    couleurs = {'BNC': (255, 60, 60), 'DE9': (60, 200, 60), 'Relais': (60, 90, 255)}
    dossier = os.path.join(DOSSIER_JEU, 'images', 'val')
    fichiers = sorted(os.listdir(dossier))[:nb_images]
    fig, axes = plt.subplots(1, len(fichiers), figsize=(5 * len(fichiers), 4), squeeze=False)
    for ax, fichier in zip(axes[0], fichiers):
        image = cv2.imread(os.path.join(dossier, fichier))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        for nom, conf, x1, y1, x2, y2 in detecter(modele, image, noms):
            couleur = couleurs.get(nom, (255, 255, 0))
            cv2.rectangle(rgb, (x1, y1), (x2, y2), couleur, 2)
            cv2.putText(rgb, f'{nom} {conf:.2f}', (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleur, 1)
        ax.imshow(rgb)
        ax.set_title(fichier, fontsize=9)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(FICHIER_MODELE), f'predictions_{MOTEUR}.png'), dpi=110)
    plt.show()


def main():
    noms = lire_classes(os.path.join(DOSSIER_JEU, 'data.yaml'))
    print(f'Keras {keras.__version__} avec le moteur {keras.backend.backend()}   Classes : {noms}')
    os.makedirs(os.path.dirname(FICHIER_MODELE), exist_ok=True)

    if ENTRAINER:
        x_train, b_train = charger_groupe('train')
        x_val, b_val = charger_groupe('val')
        modele = creer_detecteur(len(noms))
        modele.compile(optimizer=keras.optimizers.Adam(1e-3), loss=creer_perte(len(noms)))
        rappels = [
            keras.callbacks.ModelCheckpoint(FICHIER_MODELE, monitor='val_loss', save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-5),
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True),
        ]
        historique = modele.fit(LotsDetection(x_train, b_train, len(noms)),
                                validation_data=LotsDetection(x_val, b_val, len(noms), augmentation=False),
                                epochs=EPOQUES, callbacks=rappels)
        plt.figure(figsize=(6, 4))
        plt.plot(historique.history['loss'], label='entraînement')
        plt.plot(historique.history['val_loss'], label='validation')
        plt.yscale('log')
        plt.xlabel('Époque')
        plt.title('Perte du détecteur Keras')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(FICHIER_MODELE), f'courbes_{MOTEUR}.png'), dpi=110)
    else:
        # compile=False : pour prédire, on n'a pas besoin de la fonction de perte
        modele = keras.models.load_model(FICHIER_MODELE, compile=False)

    evaluer(modele, noms)
    afficher_predictions(modele, noms)


if __name__ == '__main__':
    main()
