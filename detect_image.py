from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source="hand.jpeg",
    imgsz=480,
    conf=0.4,
    save=True,
)
print("Готово! Результат сохранён в runs/detect/predict")
