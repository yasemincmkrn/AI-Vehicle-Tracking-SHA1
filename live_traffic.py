import cv2
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from collections import defaultdict

model = YOLO("yolov8n.pt")
video_path = "videos/traffic.mp4"

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if not cap.isOpened() or fps <= 0:
    raise ValueError("Video açılamadı veya FPS bilgisi okunamadı.")

LINE_Y = height // 2

previous_positions = {}
counted_ids = set()

incoming = defaultdict(int)
outgoing = defaultdict(int)

frame_number = 0

# Canlı grafik
plt.ion()
fig, ax = plt.subplots(figsize=(10, 5))

line_in, = ax.plot([], [], marker="o", label="Gelen araçlar")
line_out, = ax.plot([], [], marker="o", label="Giden araçlar")

ax.set_title("Canlı Trafik Yoğunluğu Analizi")
ax.set_xlabel("Video süresi (saniye)")
ax.set_ylabel("Araç geçiş sayısı")
ax.legend()
ax.grid(True)

print("Canlı trafik analizi başladı...")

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
    current_second = int(frame_number / fps)

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            center_y = int((y1 + y2) / 2)

            if track_id in previous_positions and track_id not in counted_ids:
                old_y = previous_positions[track_id]

                # Yukarıdan aşağıya: gelen araç
                if old_y < LINE_Y and center_y >= LINE_Y:
                    incoming[current_second] += 1
                    counted_ids.add(track_id)

                # Aşağıdan yukarıya: giden araç
                elif old_y > LINE_Y and center_y <= LINE_Y:
                    outgoing[current_second] += 1
                    counted_ids.add(track_id)

            previous_positions[track_id] = center_y

    # Grafiği her 5 karede bir güncelle
    if frame_number % 5 == 0:
        seconds = list(range(current_second + 1))

        in_values = [incoming[s] for s in seconds]
        out_values = [outgoing[s] for s in seconds]

        line_in.set_data(seconds, in_values)
        line_out.set_data(seconds, out_values)

        ax.set_xlim(0, max(10, current_second + 1))
        ax.set_ylim(0, max(5, max(in_values + out_values) + 2))

        fig.canvas.draw_idle()
        plt.pause(0.001)

cap.release()

# Saniyelik verileri CSV'ye aktar
last_second = int(frame_number / fps)

data = pd.DataFrame({
    "Saniye": range(last_second + 1),
    "Gelen Araç": [incoming[s] for s in range(last_second + 1)],
    "Giden Araç": [outgoing[s] for s in range(last_second + 1)]
})

data.to_csv("outputs/live_traffic.csv", index=False)

print("\nTRAFİK ANALİZİ TAMAMLANDI")
print("Toplam gelen:", sum(incoming.values()))
print("Toplam giden:", sum(outgoing.values()))

plt.ioff()
plt.savefig("outputs/live_traffic_graph.png")
plt.show()

print("\nGrafik ve CSV outputs klasörüne kaydedildi.")
