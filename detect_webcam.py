import cv2
from ultralytics import YOLO

model = YOLO("best.pt")
cap = cv2.VideoCapture(0)

seen_frames = 0
lost_frames = 0
last_box = None
last_label = ""

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    results = model.predict(
        source=frame, imgsz=320, conf=0.35, verbose=False
    )
    boxes = results[0].boxes

    if len(boxes) > 0:
        # Берём детекцию с наибольшей уверенностью
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = map(int, boxes.xyxy[best_idx].tolist())
        conf_val = float(boxes.conf[best_idx])
        cls_name = model.names[int(boxes.cls[best_idx])]

        seen_frames += 1
        lost_frames = 0
        if seen_frames >= 2:
            last_box = (x1, y1, x2, y2)
            last_label = f"{cls_name} {conf_val:.2f}"
    else:
        lost_frames += 1
        seen_frames = 0
        if lost_frames > 4:
            last_box = None

    if last_box is not None:
        x1, y1, x2, y2 = last_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            last_label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Hand Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
