import cv2
import os
import threading
import queue
import tkinter as tk
from tkinter import ttk
from collections import defaultdict

import pandas as pd
from PIL import Image, ImageTk
from ultralytics import YOLO

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# AYARLAR
VIDEO_PATH = "videos/traffic.mp4"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LINE_Y = None
stop_event = threading.Event()
updates = queue.Queue(maxsize=1)

incoming = defaultdict(int)
outgoing = defaultdict(int)
previous_positions = {}
counted_ids = set()

total_in = 0
total_out = 0

# MODEL
model = YOLO("yolov8n.pt")


def send_update(data):
    if updates.full():
        try:
            updates.get_nowait()
        except queue.Empty:
            pass

    try:
        updates.put_nowait(data)
    except queue.Full:
        pass


def analyze_video():
    global total_in, total_out

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not cap.isOpened() or fps <= 0:
        send_update({"error": "Video açılamadı veya FPS okunamadı."})
        return

    line_y = height // 2
    frame_number = 0

    try:
        for result in model.track(
            source=VIDEO_PATH,
            tracker="bytetrack.yaml",
            classes=[2, 3, 5, 7],
            conf=0.30,
            device="mps",
            stream=True,
            persist=True,
            verbose=False
        ):
            if stop_event.is_set():
                break

            frame_number += 1
            second = int(frame_number / fps)

            frame = result.orig_img.copy()
            active_count = 0

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()
                classes = result.boxes.cls.int().cpu().tolist()

                active_count = len(ids)

                for box, track_id, cls in zip(boxes, ids, classes):
                    x1, y1, x2, y2 = map(int, box)
                    center_y = (y1 + y2) // 2

                    label = model.names[cls]

                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2),
                        (0, 255, 0), 2
                    )

                    cv2.putText(
                        frame, f"{label} ID:{track_id}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 2
                    )

                    if track_id in previous_positions and track_id not in counted_ids:
                        old_y = previous_positions[track_id]

                        if old_y < line_y and center_y >= line_y:
                            incoming[second] += 1
                            total_in += 1
                            counted_ids.add(track_id)

                        elif old_y > line_y and center_y <= line_y:
                            outgoing[second] += 1
                            total_out += 1
                            counted_ids.add(track_id)

                    previous_positions[track_id] = center_y

            cv2.putText(
                frame, f"IN: {total_in}   OUT: {total_out}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2
            )

            # Yaklaşık yoğunluk göstergesi
            if active_count <= 4:
                density = "DUSUK"
            elif active_count <= 9:
                density = "ORTA"
            else:
                density = "YUKSEK"

            seconds = list(range(second + 1))

            send_update({
                "frame": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                "incoming": total_in,
                "outgoing": total_out,
                "active": active_count,
                "density": density,
                "seconds": seconds,
                "in_values": [incoming[s] for s in seconds],
                "out_values": [outgoing[s] for s in seconds]
            })

    except Exception as e:
        send_update({"error": str(e)})

    finally:
        cap.release()

        last_second = int(frame_number / fps) if fps > 0 else 0

        data = pd.DataFrame({
            "Saniye": range(last_second + 1),
            "Gelen Araç": [incoming[s] for s in range(last_second + 1)],
            "Giden Araç": [outgoing[s] for s in range(last_second + 1)]
        })

        data.to_csv(
            os.path.join(OUTPUT_DIR, "dashboard_traffic.csv"),
            index=False
        )


# ARAYÜZ - MODERN TASARIM
root = tk.Tk()
root.title("AI Traffic Monitoring Center")
root.geometry("1280x820")
root.minsize(1050, 700)
root.configure(bg="#0b1120")

# Ana pencere
root.grid_columnconfigure(0, weight=1)
root.grid_rowconfigure(2, weight=1)

# ÜST BAŞLIK
header = tk.Frame(root, bg="#111c30", padx=25, pady=17)
header.grid(row=0, column=0, sticky="ew", padx=15, pady=(15, 10))

tk.Label(
    header,
    text="AI TRAFFIC MONITOR",
    bg="#111c30",
    fg="#38bdf8",
    font=("Arial", 22, "bold")
).pack(side="left")

tk.Label(
    header,
    text="● SYSTEM ONLINE",
    bg="#111c30",
    fg="#22c55e",
    font=("Arial", 11, "bold")
).pack(side="right")

# İSTATİSTİK KARTLARI
stats = tk.Frame(root, bg="#0b1120")
stats.grid(row=1, column=0, sticky="ew", padx=15, pady=8)

def create_card(parent, title, color):
    card = tk.Frame(
        parent, bg="#17243a",
        padx=15, pady=15,
        highlightbackground="#263750",
        highlightthickness=1
    )
    card.pack(side="left", fill="both", expand=True, padx=6)

    tk.Label(
        card, text=title,
        bg="#17243a", fg="#94a3b8",
        font=("Arial", 10, "bold")
    ).pack(anchor="w")

    value = tk.Label(
        card, text="0",
        bg="#17243a", fg=color,
        font=("Arial", 25, "bold")
    )
    value.pack(anchor="w", pady=(7, 0))
    return value

in_label = create_card(stats, "GELEN ARAÇ", "#22c55e")
out_label = create_card(stats, "GİDEN ARAÇ", "#38bdf8")
active_label = create_card(stats, "AKTİF ARAÇ", "#facc15")
density_label = create_card(stats, "TRAFİK YOĞUNLUĞU", "#a78bfa")

# ANA İÇERİK
main = tk.Frame(root, bg="#0b1120")
main.grid(row=2, column=0, sticky="nsew", padx=15, pady=8)
main.grid_columnconfigure(0, weight=3)
main.grid_columnconfigure(1, weight=2)
main.grid_rowconfigure(0, weight=1)

# SOL: CANLI KAMERA
left = tk.Frame(
    main, bg="#17243a",
    padx=12, pady=12,
    highlightbackground="#263750",
    highlightthickness=1
)
left.grid(row=0, column=0, sticky="nsew", padx=6)

tk.Label(
    left, text="LIVE CAMERA  |  YOLO TRACKING",
    bg="#17243a", fg="#f8fafc",
    font=("Arial", 13, "bold")
).pack(anchor="w", pady=(0, 12))

video_label = tk.Label(left, bg="#050914")
video_label.pack(fill="both", expand=True)

# SAĞ: TRAFİK GRAFİĞİ
right = tk.Frame(
    main, bg="#17243a",
    padx=12, pady=12,
    highlightbackground="#263750",
    highlightthickness=1
)
right.grid(row=0, column=1, sticky="nsew", padx=6)

tk.Label(
    right, text="TRAFFIC ANALYTICS",
    bg="#17243a", fg="#f8fafc",
    font=("Arial", 13, "bold")
).pack(anchor="w", pady=(0, 12))

fig = matplotlib.figure.Figure(figsize=(5, 4), dpi=90)
fig.patch.set_facecolor("#17243a")
ax = fig.add_subplot(111)
ax.set_facecolor("#111c30")

line_in, = ax.plot(
    [], [], color="#22c55e",
    linewidth=2.5, label="Gelen"
)
line_out, = ax.plot(
    [], [], color="#38bdf8",
    linewidth=2.5, label="Giden"
)

ax.set_xlabel("Saniye", color="#cbd5e1")
ax.set_ylabel("Araç geçişi", color="#cbd5e1")
ax.tick_params(colors="#cbd5e1")
ax.grid(color="#64748b", alpha=0.2)
ax.legend(
    facecolor="#17243a",
    labelcolor="white",
    edgecolor="#263750"
)

for spine in ax.spines.values():
    spine.set_color("#475569")

fig.tight_layout()

chart = FigureCanvasTkAgg(fig, master=right)
chart.get_tk_widget().pack(fill="both", expand=True)

# ALT DURUM ÇUBUĞU
status_label = tk.Label(
    root,
    text="Sistem başlatılıyor...",
    bg="#111c30",
    fg="#94a3b8",
    font=("Arial", 10),
    anchor="w",
    padx=20,
    pady=12
)
status_label.grid(row=3, column=0, sticky="ew", padx=15, pady=(5, 15))

def refresh_dashboard():
    try:
        while True:
            data = updates.get_nowait()

            if "error" in data:
                status_label.config(text="Hata: " + data["error"])
                continue

            image = Image.fromarray(data["frame"])
            image.thumbnail((600, 400))
            photo = ImageTk.PhotoImage(image)

            video_label.config(image=photo)
            video_label.image = photo

            in_label.config(text=str(data["incoming"]))
            out_label.config(text=str(data["outgoing"]))
            active_label.config(text=str(data["active"]))
            density_label.config(text=data["density"])

            seconds = data["seconds"]
            line_in.set_data(seconds, data["in_values"])
            line_out.set_data(seconds, data["out_values"])

            ax.set_xlim(0, max(10, seconds[-1] + 1))
            highest = max(data["in_values"] + data["out_values"] + [0])
            ax.set_ylim(0, max(5, highest + 2))

            chart.draw_idle()
            status_label.config(text="Canlı analiz devam ediyor...")

    except queue.Empty:
        pass

    root.after(40, refresh_dashboard)


def close_app():
    stop_event.set()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", close_app)

threading.Thread(target=analyze_video, daemon=True).start()
refresh_dashboard()

root.mainloop()
