import cv2
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from collections import defaultdict

model = YOLO("yolov8n.pt")
video_path = "videos/traffic.mp4"

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if not cap.isOpened() or fps <= 0:
    raise ValueError("Video açılamadı veya FPS bilgisi okunamadı.")

LINE_Y = height // 2

previous_positions = {}
counted_ids = set()
incoming = defaultdict(int)
outgoing = defaultdict(int)

frame_number = 0

plt.ion()
fig, ax = plt.subplots(figsize=(9, 5))

line_in, = ax.plot([], [], marker="o", label="Gelen araçlar")
line_out, = ax.plot([], [], marker="o", label="Giden araçlar")

ax.set_title("Canlı Trafik Analizi")
ax.set_xlabel("Saniye")
ax.set_ylabel("Araç sayısı")
ax.legend()
ax.grid(True)

# OpenCV video penceresi
cv2.namedWindow("YOLO - Canli Arac Takibi", cv2.WINDOW_NORMAL)

print("Canlı video ve grafik başlatıldı.")
print("Çıkmak için video penceresinde Q tuşuna bas.")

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

    frame = result.orig_img.copy()

    # Sanal çizgi
    cv2.line(frame, (0, LINE_Y), (width, LINE_Y), (0, 255, 255), 3)

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()

        for box, track_id, cls in zip(boxes, ids, classes):
            x1, y1, x2, y2 = map(int, box)
            center_y = (y1 + y2) // 2

            label = model.names[cls]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, f"{label} ID:{track_id}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )

            if track_id in previous_positions and track_id not in counted_ids:
                old_y = previous_positions[track_id]

                if old_y < LINE_Y and center_y >= LINE_Y:
                    incoming[current_second] += 1
                    counted_ids.add(track_id)

                elif old_y > LINE_Y and center_y <= LINE_Y:
                    outgoing[current_second] += 1
                    counted_ids.add(track_id)

            previous_positions[track_id] = center_y

    total_in = sum(incoming.values())
    total_out = sum(outgoing.values())

    cv2.putText(frame, f"Incoming: {total_in}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Outgoing: {total_out}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 150, 0), 2)

    cv2.imshow("YOLO - Canli Arac Takibi", frame)

    if frame_number % 5 == 0:
        seconds = list(range(current_second + 1))
        in_values = [incoming[s] for s in seconds]
        out_values = [outgoing[s] for s in seconds]

        line_in.set_data(seconds, in_values)
        line_out.set_data(seconds, out_values)

        ax.set_xlim(0, max(10, current_second + 1))
        ax.set_ylim(0, max(5, max(in_values + out_values) + 2))

        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

data = pd.DataFrame({
    "Saniye": range(int(frame_number / fps) + 1),
    "Gelen Araç": [incoming[s] for s in range(int(frame_number / fps) + 1)],
    "Giden Araç": [outgoing[s] for s in range(int(frame_number / fps) + 1)]
})

data.to_csv("outputs/live_traffic.csv", index=False)

plt.ioff()
plt.savefig("outputs/live_traffic_graph.png")
plt.show()

print("\nToplam gelen:", sum(incoming.values()))
print("Toplam giden:", sum(outgoing.values()))
print("Analiz kaydedildi.")
