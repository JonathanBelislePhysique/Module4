"""Segmentation d'instances en temps réel avec un modèle YOLO-seg déjà entraîné.

Touches : q = quitter
"""
import cv2
import numpy as np
from ultralytics import YOLO

from utils_m4 import ouvrir_camera, choisir_device, ecrire_texte

INDEX_CAMERA = 0
CLASSES = None #[0, 67]   # 0 = 'person', 67 = 'cell phone'

modele = YOLO('yolo26n-seg.pt')  # modèle de segmentation (suffixe -seg)
device = choisir_device()

capture = ouvrir_camera(INDEX_CAMERA)
if capture is None:
    raise SystemExit('Aucune caméra trouvée')

while True:
    ok, image = capture.read()
    if not ok:
        break

    resultat = modele.predict(image, classes=CLASSES, conf=0.5, device=device, verbose=False)[0]

    if resultat.masks is not None:
        calque = image.copy()
        textes = []
        # masks.xy : liste de contours (polygones) en pixels, un par objet
        for polygone, boite in zip(resultat.masks.xy, resultat.boxes):
            nom = modele.names[int(boite.cls[0])]
            points = polygone.astype(np.int32)
            cv2.fillPoly(calque, [points], (0, 200, 0))

            # Aire et centre de gravité calculés à partir du contour
            moments = cv2.moments(points)
            if moments['m00'] > 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                textes.append((f'{nom} aire={moments["m00"]:.0f} px', (cx, cy)))

        # Mélange de l'image et du calque (40 % de vert), puis contours et textes par-dessus
        image = cv2.addWeighted(calque, 0.4, image, 0.6, 0)
        cv2.polylines(image, [p.astype(np.int32) for p in resultat.masks.xy], True, (0, 255, 0), 2)
        for texte, position in textes:
            cv2.circle(image, position, 4, (0, 0, 255), cv2.FILLED)
            ecrire_texte(image, texte, position)

    cv2.imshow('Segmentation (q pour quitter)', image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()
