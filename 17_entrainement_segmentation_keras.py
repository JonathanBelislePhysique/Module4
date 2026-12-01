"""Segmentation sémantique avec Keras : petit réseau U-Net entraîné sur nos masques.

Keras 3 est « multi-moteur » : le même code peut s'exécuter avec TensorFlow ou avec PyTorch.
On choisit le moteur avec la constante MOTEUR ci-dessous :
- 'tensorflow' : dans venv_tensorflow (sous Windows natif : CPU seulement);
- 'torch'      : dans venv_m4, après « pip install keras » (utilise le GPU NVIDIA avec CUDA).

À exécuter après avoir créé les masques avec 16_polygones_vers_masques.py.

Avec peu d'images (une quinzaine), trois choses sont essentielles :
- une augmentation de données forte, répétée plusieurs fois par époque;
- une perte qui ne se laisse pas « tromper » par l'arrière-plan (entropie croisée + Dice);
- des couches BatchNormalization qui s'adaptent assez vite (momentum=0.9).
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

DOSSIER_JEU = os.path.join(BASE_DIR, 'datasets', 'segmentation')
FICHIER_MODELE = os.path.join(BASE_DIR, 'runs', 'keras', 'unet.keras')
TAILLE = 256        # les images sont redimensionnées en TAILLE x TAILLE
EPOQUES = 150
LOT = 8             # taille de lot (batch)
REPETITIONS = 20    # chaque image est vue 20 fois par époque, avec une augmentation différente


def afficher_materiel():
    """Indique le moteur utilisé et s'il y a un GPU."""
    if MOTEUR == 'torch':
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun (CPU)'
        print(f'Keras {keras.__version__} avec PyTorch {torch.__version__}  -  GPU : {gpu}')
    else:
        import tensorflow as tf
        gpu = tf.config.list_physical_devices('GPU') or 'aucun (CPU)'
        print(f'Keras {keras.__version__} avec TensorFlow {tf.__version__}  -  GPU : {gpu}')


def lire_classes(chemin_yaml):
    """Lit la liste des noms de classes dans data.yaml (sans dépendre de PyYAML)."""
    noms, dans_names = [], False
    with open(chemin_yaml, encoding='utf-8') as f:
        for ligne in f:
            if ligne.startswith('names:'):
                dans_names = True
            elif dans_names and ':' in ligne and ligne.startswith(' '):
                noms.append(ligne.split(':', 1)[1].strip())
    return noms


def charger_groupe(groupe):
    """Charge toutes les images et tous les masques d'un groupe en mémoire."""
    dossier_images = os.path.join(DOSSIER_JEU, 'images', groupe)
    images, masques = [], []
    for fichier in sorted(os.listdir(dossier_images)):
        nom = os.path.splitext(fichier)[0]
        image = cv2.imread(os.path.join(dossier_images, fichier))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        masque = cv2.imread(os.path.join(DOSSIER_JEU, 'masks', groupe, nom + '.png'), cv2.IMREAD_GRAYSCALE)
        # INTER_NEAREST pour le masque : on ne veut pas inventer de valeurs entre deux classes
        images.append(cv2.resize(image, (TAILLE, TAILLE), interpolation=cv2.INTER_AREA))
        masques.append(cv2.resize(masque, (TAILLE, TAILLE), interpolation=cv2.INTER_NEAREST))
    x = np.array(images, dtype=np.float32) / 255.0   # (N, TAILLE, TAILLE, 3), valeurs 0 à 1
    y = np.array(masques, dtype=np.int32)[..., None]  # (N, TAILLE, TAILLE, 1), valeurs 0 à nb_classes-1
    return x, y


def augmenter(image, masque, rng):
    """Augmentation : la MÊME transformation géométrique est appliquée à l'image et au masque.
    Les modifications de couleur ne touchent que l'image."""
    # Géométrie : miroirs et rotations de 90°
    if rng.random() < 0.5:
        image, masque = image[:, ::-1], masque[:, ::-1]
    if rng.random() < 0.5:
        image, masque = image[::-1], masque[::-1]
    k = rng.integers(4)
    image, masque = np.rot90(image, k), np.rot90(masque, k)
    # Zoom aléatoire : on découpe une zone de 70 % à 100 % de l'image, puis on la ramène à TAILLE
    cote = int(TAILLE * rng.uniform(0.7, 1.0))
    y0, x0 = rng.integers(TAILLE - cote + 1), rng.integers(TAILLE - cote + 1)
    image = cv2.resize(image[y0:y0 + cote, x0:x0 + cote], (TAILLE, TAILLE), interpolation=cv2.INTER_LINEAR)
    masque = cv2.resize(masque[y0:y0 + cote, x0:x0 + cote], (TAILLE, TAILLE), interpolation=cv2.INTER_NEAREST)
    # Couleur : luminosité, contraste et saturation (image seulement)
    image = image + rng.uniform(-0.15, 0.15)
    image = (image - image.mean()) * rng.uniform(0.8, 1.2) + image.mean()
    gris = image.mean(axis=-1, keepdims=True)
    image = gris + (image - gris) * rng.uniform(0.8, 1.2)
    return np.clip(image, 0.0, 1.0).astype(np.float32), masque[..., None]


class LotsAugmentes(keras.utils.PyDataset):
    """Fournit les lots d'entraînement à Keras, avec une nouvelle augmentation à chaque passage.
    PyDataset fonctionne avec tous les moteurs (TensorFlow, PyTorch, JAX)."""

    def __init__(self, x, y):
        super().__init__()
        self.x, self.y = x, y
        self.rng = np.random.default_rng()
        self.ordre = np.arange(len(x) * REPETITIONS) % len(x)
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.ordre) / LOT))  # nombre de lots par époque

    def __getitem__(self, i):
        indices = self.ordre[i * LOT:(i + 1) * LOT]
        paires = [augmenter(self.x[j], self.y[j, ..., 0], self.rng) for j in indices]
        return np.stack([p[0] for p in paires]), np.stack([p[1] for p in paires]).astype(np.int32)

    def on_epoch_end(self):
        self.rng.shuffle(self.ordre)  # nouvel ordre à chaque époque


def bloc_conv(x, filtres):
    # momentum=0.9 : les statistiques utilisées en prédiction s'ajustent assez vite,
    # même avec peu d'images (avec la valeur par défaut, 0.99, le réseau ne prédit que le fond)
    for _ in range(2):
        x = layers.Conv2D(filtres, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation('relu')(x)
    return x


def creer_unet(nb_classes, filtres=(16, 32, 64, 128, 256)):
    """U-Net : un encodeur qui réduit l'image, un décodeur qui la ramène à sa taille,
    et des connexions directes (skip connections) qui conservent les détails fins."""
    entree = keras.Input((TAILLE, TAILLE, 3))
    x, sauts = entree, []
    for f in filtres[:-1]:                       # encodeur
        x = bloc_conv(x, f)
        sauts.append(x)
        x = layers.MaxPooling2D()(x)
    x = bloc_conv(x, filtres[-1])                # goulot
    x = layers.Dropout(0.3)(x)                   # limite le surapprentissage
    for f, saut in zip(reversed(filtres[:-1]), reversed(sauts)):  # décodeur
        x = layers.Conv2DTranspose(f, 2, strides=2, padding='same')(x)
        x = layers.Concatenate()([x, saut])
        x = bloc_conv(x, f)
    sortie = layers.Conv2D(nb_classes, 1, activation='softmax')(x)  # une probabilité par classe
    return keras.Model(entree, sortie, name='unet')


def creer_perte(nb_classes):
    """Entropie croisée + Dice.
    Le fond occupe environ 90 % des pixels : avec l'entropie croisée seule, prédire « fond »
    partout donne déjà une perte faible. Le Dice mesure le recouvrement de chaque objet,
    peu importe sa taille, et force le réseau à trouver les pièces.
    On utilise keras.ops (et non tf.* ou torch.*) pour que la perte fonctionne avec tous les moteurs."""

    def perte(y_vrai, y_predit):
        y_vrai_1h = ops.one_hot(ops.cast(y_vrai[..., 0], 'int32'), nb_classes)  # (B, T, T, classes)
        # Entropie croisée : -log(probabilité donnée à la bonne classe), moyenne sur les pixels
        entropie = -ops.mean(ops.sum(y_vrai_1h * ops.log(ops.clip(y_predit, 1e-7, 1.0)), axis=-1))
        # Dice par image et par classe
        inter = ops.sum(y_vrai_1h * y_predit, axis=(1, 2))
        total = ops.sum(y_vrai_1h + y_predit, axis=(1, 2))
        dice = (2 * inter + 1) / (total + 1)                     # 1 = recouvrement parfait
        return entropie + (1 - ops.mean(dice[:, 1:]))            # [:, 1:] : sans le fond

    return perte


class IoUMoyen(keras.metrics.Metric):
    """IoU moyen sur toutes les classes, calculé avec keras.ops.
    Remplace keras.metrics.MeanIoU, qui est très lent avec le moteur PyTorch
    (il ralentit chaque lot d'un facteur 5 à 10, surtout sur le GPU)."""

    def __init__(self, nb_classes, name='iou', **kwargs):
        super().__init__(name=name, **kwargs)
        self.nb_classes = nb_classes
        # Totaux accumulés sur tous les lots de l'époque, une valeur par classe
        self.intersection = self.add_variable(shape=(nb_classes,), initializer='zeros', name='intersection')
        self.union = self.add_variable(shape=(nb_classes,), initializer='zeros', name='union')

    def update_state(self, y_vrai, y_predit, sample_weight=None):
        vrai = ops.one_hot(ops.cast(y_vrai[..., 0], 'int32'), self.nb_classes)    # (B, T, T, classes)
        predit = ops.one_hot(ops.argmax(y_predit, axis=-1), self.nb_classes)       # classe la plus probable
        inter = ops.sum(vrai * predit, axis=(0, 1, 2))
        self.intersection.assign_add(inter)
        self.union.assign_add(ops.sum(vrai, axis=(0, 1, 2)) + ops.sum(predit, axis=(0, 1, 2)) - inter)

    def result(self):
        return ops.mean(self.intersection / ops.maximum(self.union, 1.0))

    def reset_state(self):
        self.intersection.assign(ops.zeros((self.nb_classes,)))
        self.union.assign(ops.zeros((self.nb_classes,)))


def main():
    afficher_materiel()
    classes = lire_classes(os.path.join(DOSSIER_JEU, 'data.yaml'))
    nb_classes = len(classes) + 1  # + 1 pour l'arrière-plan
    print(f'Classes : {["fond"] + classes}')

    x_train, y_train = charger_groupe('train')
    x_val, y_val = charger_groupe('val')
    print(f'Entraînement : {x_train.shape}   Validation : {x_val.shape}')

    modele = creer_unet(nb_classes)
    modele.summary()
    modele.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=creer_perte(nb_classes),
        metrics=['accuracy', IoUMoyen(nb_classes)],
    )

    os.makedirs(os.path.dirname(FICHIER_MODELE), exist_ok=True)
    rappels = [
        keras.callbacks.ModelCheckpoint(FICHIER_MODELE, monitor='val_iou', mode='max', save_best_only=True),
        # Divise le taux d'apprentissage par 2 quand la validation ne s'améliore plus
        keras.callbacks.ReduceLROnPlateau(monitor='val_iou', mode='max', factor=0.5, patience=8, min_lr=1e-5),
        keras.callbacks.EarlyStopping(monitor='val_iou', mode='max', patience=25, restore_best_weights=True),
    ]
    historique = modele.fit(LotsAugmentes(x_train, y_train), validation_data=(x_val, y_val),
                            batch_size=LOT, epochs=EPOQUES, callbacks=rappels)
    print(f"Meilleur IoU de validation : {max(historique.history['val_iou']):.3f}")

    # Courbes d'apprentissage
    h = historique.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(h['loss'], label='entraînement')
    ax1.plot(h['val_loss'], label='validation')
    ax1.set_title('Perte')
    ax2.plot(h['iou'], label='entraînement')
    ax2.plot(h['val_iou'], label='validation')
    ax2.set_title('IoU moyen (plus haut = meilleur)')
    for ax in (ax1, ax2):
        ax.set_xlabel('Époque')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(FICHIER_MODELE), f'courbes_{MOTEUR}.png'), dpi=120)
    plt.show()


if __name__ == '__main__':
    main()
