# AI Vehicle Tracking & Traffic Monitoring System

An AI-powered vehicle detection, tracking, and traffic monitoring application built with **Python** and **YOLOv8**. It analyzes traffic videos, tracks vehicles, monitors flow direction, and visualizes statistics through an interactive dashboard.

---

## Dashboard Preview

![Dashboard Preview](dashboard.png)

---

## Project Demo

▶️ [Watch Dashboard Demo](https://drive.google.com/file/d/1h3CsLOMTtZ2LZmsVedIAkw2ariYsGAXz/view?usp=sharing)

---

## Key Features

* **Vehicle Detection:** Detects cars, motorcycles, buses, and trucks using YOLOv8.
* **Object Tracking:** Tracks individual vehicles across frames with ByteTrack.
* **Vehicle Counting:** Counts detected vehicles and prevents duplicates using tracking IDs.
* **Traffic Flow Analysis:** Monitors incoming and outgoing vehicle movements.
* **Interactive Dashboard:** Combines video output, statistics, and graphs in a single interface.
* **Traffic Density Estimation:** Provides an approximate density indicator.
* **Data Visualization & Export:** Plots dynamic charts and exports results to CSV.

---

## Technologies Used

| Technology | Purpose |
| :--- | :--- |
| **Python** | Main programming language |
| **YOLOv8** | Object detection |
| **ByteTrack** | Multi-object tracking |
| **OpenCV** | Video processing |
| **Tkinter** | Dashboard interface |
| **Matplotlib** | Data visualization |
| **Pandas** | Data analysis and CSV export |
| **PyTorch** | Deep learning backend |

---

## Project Structure

```text
AI-Vehicle-Tracking/
├── dashboard.py
├── main.py
├── live_dashboard.py
├── live_traffic.py
├── traffic_analysis.py
├── requirements.txt
├── README.md
├── dashboard.png
├── videos/
├── outputs/
└── yolov8n.pt
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yasemincmkrn/AI-Vehicle-Tracking-SHA1.git](https://github.com/yasemincmkrn/AI-Vehicle-Tracking-SHA1.git)
   ```

2. **Navigate to the project directory:**
   ```bash
   cd AI-Vehicle-Tracking-SHA1
   ```

3. **Create a virtual environment:**
   ```bash
   python3 -m venv .venv
   ```

4. **Activate the environment:**
   ```bash
   source .venv/bin/activate
   ```

5. **Install the required libraries:**
   ```bash
   pip install -r requirements.txt
   ```

6. **Place your traffic video** inside the `videos/` directory as `traffic.mp4`.

---

## Run the Application

Start the main dashboard:

```bash
python3 dashboard.py
```

---

## Future Improvements

* Real-time traffic monitoring using live camera streams.
* Improved vehicle classification and tracking accuracy.
* Advanced traffic density estimation.
* Vehicle speed estimation.
* Traffic analytics and reporting.
* Web-based dashboard integration.

---

## Limitations

* Vehicle detection and tracking accuracy may vary depending on video quality, lighting conditions, camera angle, and object occlusion.
* Traffic density is currently estimated using a simplified approach and is not a calibrated real-world traffic measurement.

---

## Author

**Yaseminnr**  
AI | Computer Vision | Python | Robotics

---

*This project was developed as a practical application of artificial intelligence and computer vision technologies in intelligent transportation systems.*