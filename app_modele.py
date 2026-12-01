"""Classe de base des applications PyQt6 du module 4 (scripts 12 et 19).

Elle s'occupe de tout ce qui est commun : la fenêtre, la caméra en direct (Live),
le chargement d'une image, le choix du modèle (YOLO ou Keras) et la liste des objets.
Les classes filles n'ont qu'à redéfinir les méthodes analyser_yolo() et analyser_keras(),
comme Chien redéfinit faire_un_son() au module 1.
"""
import os
import time

os.environ.setdefault('KERAS_BACKEND', 'torch')  # moteur de Keras : à définir AVANT « import keras »

import cv2
import keras
from PyQt6 import QtWidgets, QtCore, QtGui
from ultralytics import YOLO

from utils_m4 import BASE_DIR, ouvrir_camera, lister_cameras, lire_image, choisir_device


class AppModele(QtWidgets.QWidget):

    def __init__(self, titre, poids_yolo, fichier_keras):
        super().__init__()
        self.setWindowTitle(titre)
        self.modele_yolo = YOLO(poids_yolo)  # modèle entraîné avec Ultralytics (best.pt)
        # Modèle Keras (.keras) : facultatif, on vérifie d'abord qu'il a été entraîné
        self.modele_keras = None
        if os.path.exists(fichier_keras):
            self.modele_keras = keras.models.load_model(fichier_keras, compile=False)
        self.device = choisir_device()       # GPU si disponible
        self.capture = None                  # webcam (cv2.VideoCapture)
        self.derniere_image = None           # pour réanalyser l'image quand on change de modèle
        self.timer = QtCore.QTimer()         # minuterie pour le mode Live
        self.setup_ui()

    # ---------- Interface (même structure qu'au module 3) ----------
    def setup_ui(self):
        self.create_widgets()
        self.modify_widgets()
        self.create_layouts()
        self.add_widgets_to_layouts()
        self.setup_connections()

    def create_widgets(self):
        self.lbl_image = QtWidgets.QLabel('Choisissez Live ou Charger une image')
        self.lbl_camera = QtWidgets.QLabel('Caméra')
        self.cmb_camera = QtWidgets.QComboBox()
        self.btn_live = QtWidgets.QPushButton('Démarrer le live')
        self.btn_charger = QtWidgets.QPushButton('Charger une image')
        self.lbl_modele = QtWidgets.QLabel('Modèle')
        self.rad_yolo = QtWidgets.QRadioButton('YOLO (Ultralytics)')
        self.rad_keras = QtWidgets.QRadioButton('Keras')
        self.lbl_objets = QtWidgets.QLabel('Objets détectés')
        self.lst_objets = QtWidgets.QListWidget()
        self.lbl_resume = QtWidgets.QLabel('')
        self.btn_quitter = QtWidgets.QPushButton('Quitter')

    def modify_widgets(self):
        css_file = os.path.join(BASE_DIR, 'style.css')
        if os.path.exists(css_file):
            with open(css_file, 'r') as f:
                self.setStyleSheet(f.read())

        self.lbl_image.setFixedSize(640, 480)
        self.lbl_image.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lbl_image.setStyleSheet('background-color: #111111;')
        self.lst_objets.setMinimumWidth(460)

        for btn in [self.btn_live, self.btn_charger, self.btn_quitter]:
            btn.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))

        # Les deux boutons radio ont le même parent : un seul peut être coché à la fois
        self.rad_yolo.setChecked(True)
        if self.modele_keras is None:
            self.rad_keras.setDisabled(True)
            self.rad_keras.setToolTip("Modèle Keras introuvable : lancer d'abord son script d'entraînement")

        # Liste des caméras disponibles (le numéro est gardé dans les données de l'item)
        for index in lister_cameras():
            self.cmb_camera.addItem(f'Caméra {index}', index)
        if self.cmb_camera.count() == 0:
            self.cmb_camera.addItem('Aucune caméra')
            self.btn_live.setDisabled(True)

    def create_layouts(self):
        self.main_layout = QtWidgets.QGridLayout(self)
        self.controle_layout = QtWidgets.QVBoxLayout()

    def add_widgets_to_layouts(self):
        self.controle_layout.addWidget(self.lbl_camera)
        self.controle_layout.addWidget(self.cmb_camera)
        self.controle_layout.addWidget(self.btn_live)
        self.controle_layout.addWidget(self.btn_charger)
        self.controle_layout.addWidget(self.lbl_modele)
        self.controle_layout.addWidget(self.rad_yolo)
        self.controle_layout.addWidget(self.rad_keras)
        self.controle_layout.addWidget(self.lbl_objets)
        self.controle_layout.addWidget(self.lst_objets)
        self.controle_layout.addWidget(self.lbl_resume)

        self.main_layout.addWidget(self.lbl_image, 0, 0, 1, 1)
        self.main_layout.addLayout(self.controle_layout, 0, 1, 1, 1)
        self.main_layout.addWidget(self.btn_quitter, 1, 1, 1, 1)

    def setup_connections(self):
        self.btn_live.clicked.connect(self.btn_live_clicked)
        self.btn_charger.clicked.connect(self.btn_charger_clicked)
        self.btn_quitter.clicked.connect(self.close)
        self.rad_yolo.toggled.connect(self.modele_change)
        self.timer.timeout.connect(self.image_suivante)

    # ---------- Mode Live (webcam) ----------
    def btn_live_clicked(self):
        if self.timer.isActive():
            self.arreter_live()
        else:
            self.demarrer_live()

    def demarrer_live(self):
        index = self.cmb_camera.currentData()
        self.capture = ouvrir_camera(index)
        if self.capture is None:
            QtWidgets.QMessageBox.warning(self, 'Erreur', f"Impossible d'ouvrir la caméra {index}.")
            return
        self.timer.start(30)  # environ 30 images par seconde (si le modèle suit)
        self.btn_live.setText('Arrêter le live')
        self.cmb_camera.setDisabled(True)

    def arreter_live(self):
        self.timer.stop()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.btn_live.setText('Démarrer le live')
        self.cmb_camera.setDisabled(False)

    def image_suivante(self):
        ok, image = self.capture.read()
        if ok:
            self.traiter(image)

    # ---------- Image chargée à partir d'un fichier ----------
    def btn_charger_clicked(self):
        self.arreter_live()
        chemin, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Choisir une image', BASE_DIR, 'Images (*.jpg *.jpeg *.png *.bmp)')
        if chemin:  # chaîne vide si l'utilisateur a annulé
            image = lire_image(chemin)
            if image is None:
                QtWidgets.QMessageBox.warning(self, 'Erreur', f'Impossible de lire {chemin}')
            else:
                self.traiter(image)

    # ---------- Choix du modèle ----------
    def modele_change(self):
        # En mode image (pas en Live), on réanalyse tout de suite l'image avec l'autre modèle
        if not self.timer.isActive() and self.derniere_image is not None:
            self.traiter(self.derniere_image)

    # ---------- Traitement commun ----------
    def traiter(self, image):
        """Applique le modèle choisi, puis affiche l'image annotée et la liste des objets."""
        self.derniere_image = image
        debut = time.perf_counter()
        if self.rad_yolo.isChecked():
            resultat = self.modele_yolo.predict(image, conf=0.5, device=self.device, verbose=False,
                                                retina_masks=True)[0]
            image_annotee, lignes, resume = self.analyser_yolo(resultat)
        else:
            image_annotee, lignes, resume = self.analyser_keras(image.copy())
        duree = (time.perf_counter() - debut) * 1000
        self.afficher_image(image_annotee)
        self.lst_objets.clear()
        self.lst_objets.addItems(lignes)
        self.lbl_resume.setText(f'{resume}   ({duree:.0f} ms)')

    def analyser_yolo(self, resultat):
        """À redéfinir dans les classes filles : analyse le résultat d'Ultralytics.
        Doit retourner : (image annotée, liste de textes pour le QListWidget, texte de résumé)."""
        raise NotImplementedError

    def analyser_keras(self, image):
        """À redéfinir dans les classes filles : applique le modèle Keras à l'image (BGR).
        Doit retourner la même chose qu'analyser_yolo()."""
        raise NotImplementedError

    def afficher_image(self, image_bgr):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)  # OpenCV : BGR, Qt : RGB
        hauteur, largeur, canaux = image_rgb.shape
        qimage = QtGui.QImage(image_rgb.data, largeur, hauteur, canaux * largeur,
                              QtGui.QImage.Format.Format_RGB888)
        pixmap = QtGui.QPixmap.fromImage(qimage)
        self.lbl_image.setPixmap(pixmap.scaled(self.lbl_image.size(),
                                               QtCore.Qt.AspectRatioMode.KeepAspectRatio))

    def closeEvent(self, event):
        # Appelée à la fermeture de la fenêtre (bouton Quitter ou X) : on libère la caméra
        self.arreter_live()
        event.accept()
