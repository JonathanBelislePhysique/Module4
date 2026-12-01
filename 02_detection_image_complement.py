from ultralytics import YOLO
model = YOLO("yolo26n.pt")
model.info()          # layer count, parameters, GFLOPs
print(model.model)

#https://arxiv.org/html/2509.25164v5