import cv2
from ultralytics import YOLO
from collections import Counter

print("YOLO modeli yukleniyor...")

model = YOLO("yolov8n.pt")

video_path = "videos/traffic.mp4"
output_path = "outputs/vehicle_counting.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Video acilamadi!")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cap.release()

writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

# Sanal sayim cizgisi
LINE_Y = height // 2

# Arac takip bilgileri
previous_positions = {}
counted_ids = set()
vehicle_classes = {}

# Gecis sayilari
counts = Counter()

print("Sanal cizgi arac sayaci baslatiliyor...")

results = model.track(
    source=video_path,
    tracker="bytetrack.yaml",
    persist=True,
    classes=[2, 3, 5, 7],
    conf=0.30,
    device="mps",
    stream=True,
    verbose=False
)

for result in results:

    frame = result.plot()

    # Sanal sayim cizgisini ciz
    cv2.line(
        frame,
        (0, LINE_Y),
        (width, LINE_Y),
        (0, 255, 255),
        3
    )

    if result.boxes.id is not None:

        ids = result.boxes.id.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()
        boxes = result.boxes.xyxy.cpu().tolist()

        for track_id, class_id, box in zip(ids, classes, boxes):

            # Aracin merkez noktasi
            center_y = int((box[1] + box[3]) / 2)

            # Aracin turunu ilk gorulmede kaydet
            if track_id not in vehicle_classes:
                vehicle_classes[track_id] = model.names[class_id]

            # Onceki konumla karsilastir
            if track_id in previous_positions:

                previous_y = previous_positions[track_id]

                crossed_line = (
                    (previous_y < LINE_Y and center_y >= LINE_Y)
                    or
                    (previous_y > LINE_Y and center_y <= LINE_Y)
                )

                # Arac daha once sayilmadiysa say
                if crossed_line and track_id not in counted_ids:

                    counted_ids.add(track_id)

                    vehicle_name = vehicle_classes[track_id]
                    counts[vehicle_name] += 1

                    print(
                        f"Vehicle ID {track_id} crossed: {vehicle_name}"
                    )

            previous_positions[track_id] = center_y

    # Ekrandaki arac sayim paneli
    cv2.rectangle(
        frame,
        (10, 10),
        (310, 175),
        (30, 30, 30),
        -1
    )

    lines = [
        f"Total Crossings: {len(counted_ids)}",
        f"Cars: {counts['car']}",
        f"Motorcycles: {counts['motorcycle']}",
        f"Buses: {counts['bus']}",
        f"Trucks: {counts['truck']}"
    ]

    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (20, 40 + i * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

    writer.write(frame)

writer.release()

print("\n--- VEHICLE COUNTING REPORT ---")
print("Total crossings:", len(counted_ids))

for name in ["car", "motorcycle", "bus", "truck"]:
    print(f"{name}: {counts[name]}")

print("\nResult:", output_path)
print("Vehicle counting completed!")
