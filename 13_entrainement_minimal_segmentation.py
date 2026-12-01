from ultralytics import YOLO

if __name__ == '__main__':  # obligatoire sous Windows (voir la section 3)
    modele = YOLO('yolo26n-seg.pt')
    modele.train(data='coco8-seg.yaml', epochs=100, imgsz=640)
