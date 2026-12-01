from ultralytics import YOLO

if __name__ == '__main__':  # obligatoire sous Windows (voir la section 3)
    modele = YOLO('yolo26n.pt')
    modele.train(data='coco8.yaml', epochs=100, imgsz=640)
