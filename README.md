# AI Vehicle Tracking and Traffic Monitoring System

An AI-powered vehicle detection, tracking, and traffic monitoring application developed using Python and YOLOv8.

## Project Overview

This project uses computer vision to detect and track vehicles in traffic videos. It provides a real-time monitoring dashboard with vehicle counting, traffic flow analysis, and visualization.

## Features

- Vehicle detection using YOLOv8.
- Multi-object tracking using ByteTrack.
- Vehicle classification: cars, motorcycles, buses, and trucks.
- Incoming and outgoing vehicle counting.
- Live traffic monitoring dashboard.
- Real-time traffic visualization.
- Traffic density estimation.
- CSV-based traffic data recording.
- Traffic analysis and graphical reports.

## Technologies Used

- Python
- YOLOv8
- Ultralytics
- PyTorch
- OpenCV
- ByteTrack
- Tinter
- Matplotlib
- Pandas
- Pillow

## Project Structure

```text
AI-Vehicle-Tracking/
│
├── dashboard.py
├── main.py
├── live_dashboard.py
├── live_traffic.py
├── traffic_analysis.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── videos/
├── outputs/
└── runs/

Installation
1. Clone the repository:
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-Vehicle-Tracking

2. Create a virtual environment:
python3 -m venv .venv
source .venv/bin/activate

3. Install dependencies:
pip install -r requirements.txt

4. Prepare the input video:
Place your traffic video inside the videos folder and name it:
traffic.mp4
The YOLOv8 model weights (yolov8n.pt) can be downloaded automatically by Ultralytics when required.

Run the Application
Start the main monitoring dashboard:
python dashboard.py
Other project modules:
python main.py
python live_traffic.py
python live_dashboard.py
python traffic_analysis.py

Traffic Monitoring Dashboard
The dashboard combines live vehicle detection, incoming and outgoing traffic statistics, traffic density estimation, and graphical analysis in one interface.

Traffic Density Estimation
Traffic density is estimated using the number of vehicles detected in the current video frame. It is a basic visual estimation rather than a calibrated measurement of real-world road congestion.

Future Improvements
Vehicle speed estimation.
License plate recognition.
Vehicle counting by road lane.
Improved traffic density analysis.
Traffic data visualization and reporting.
Integration with live traffic cameras.

Author
Developed as a computer vision and artificial intelligence project.

License
This project is intended for educational and development purposes.

## Dashboard Preview

![AI Vehicle Tracking Dashboard](dashboard.png)

## Project Demo

Watch the dashboard in action:

[▶ Watch Dashboard Demo](Dashboard-demo.small.mov)
