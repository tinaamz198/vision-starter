from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict(source="hand.jpeg", conf=0.4, save=True)
