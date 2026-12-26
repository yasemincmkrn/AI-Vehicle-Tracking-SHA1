import cv2
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from collections import defaultdict

model = YOLO("yolov8n.pt")

video_path = "videos/traffic.mp4"
cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    raise ValueError("Video FPS bilgisi okunamadı.")

LINE_Y = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) // 2)

previous_positions = {}
counted_ids = set()
crossings_by_minute = defaultdict(int)

frame_number = 0

for result in model.track(
    source=video_path,
    tracker="bytetrack.yaml",
    classes=[2, 3, 5, 7],
    conf=0.30,
    device="mps",
    stream=True,
    persist=True,
    verbose=False
):
    frame_number += 1
    video_seconds = frame_number / fps
    minute = int(video_seconds // 60) + 1

    if result.boxes is None or result.boxes.id is None:
        continue

    boxes = result.boxes.xyxy.cpu().numpy()
    ids = result.boxes.id.int().cpu().tolist()

    for box, track_id in zip(boxes, ids):
        x1, y1, x2, y2 = box
        center_y = int((y1 + y2) / 2)

        if track_id in previous_positions:
            old_y = previous_positions[track_id]

            crossed = (
                (old_y < LINE_Y and center_y >= LINE_Y)
                or
                (old_y > LINE_Y and center_y <= LINE_Y)
            )

            if crossed and track_id not in counted_ids:
                counted_ids.add(track_id)
                crossings_by_minute[minute] += 1

        previous_positions[track_id] = center_y

cap.release()

# CSV dosyasını oluştur
data = pd.DataFrame({
    "Dakika": list(range(1, max(crossings_by_minute.keys(), default=0) + 1))
})

data["Araç Geçişi"] = [
    crossings_by_minute.get(minute, 0)
    for minute in data["Dakika"]
]

data.to_csv("outputs/traffic_analysis.csv", index=False)

print("\nDAKİKA BAZLI TRAFİK ANALİZİ")
print(data.to_string(index=False))
print("\nToplam geçiş:", data["Araç Geçişi"].sum())

# Grafik oluştur
if not data.empty:
    plt.figure(figsize=(10, 5))
    plt.plot(data["Dakika"], data["Araç Geçişi"], marker="o")
    plt.title("Dakika Bazlı Araç Geçiş Analizi")
    plt.xlabel("Dakika")
    plt.ylabel("Araç Geçiş Sayısı")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/traffic_graph.png")
    plt.show()

print("\nCSV ve grafik dosyaları outputs klasörüne kaydedildi.")
