AI Vehicle Tracking & Traffic Monitoring System
An AI-powered vehicle detection, tracking, and traffic monitoring application developed using Python and YOLOv8.
The project analyzes traffic videos, detects and tracks vehicles, monitors traffic flow, and visualizes traffic statistics through an interactive dashboard.
Dashboard Preview
Project Demo
Watch the dashboard in action:
▶ Watch Dashboard Demo
Key Features
* Vehicle Detection: Detects cars, motorcycles, buses, and trucks using YOLOv8.
* Object Tracking: Tracks individual vehicles using ByteTrack.
* Vehicle Counting: Counts detected vehicles and prevents duplicate counting using tracking IDs.
* Traffic Flow Analysis: Monitors incoming and outgoing vehicle movements.
* Interactive Dashboard: Displays video, traffic statistics, and graphs in a single interface.
* Traffic Density Estimation: Provides an approximate traffic density indicator.
* Data Visualization: Displays incoming and outgoing vehicle statistics through dynamic charts.
* CSV Data Export: Saves traffic monitoring results for further analysis.
Technologies Used
Technology	Purpose
Python	Main programming language
YOLOv8	Object detection
ByteTrack	Object tracking
OpenCV	Video processing
Tkinter	Dashboard interface
Matplotlib	Data visualization
Pandas	Data analysis and CSV operations
PyTorch	Deep learning framework
Project Structure
AI-Vehicle-Tracking/
│
├── dashboard.py
├── main.py
├── live_dashboard.py
├── live_traffic.py
├── traffic_analysis.py
├── requirements.txt
├── README.md
├── dashboard.png
├── Dashboard-demo.small.mov
│
├── videos/
├── outputs/
└── yolov8n.pt
Installation
1. Clone the repository:
git clone https://github.com/yasemincmkrn/AI-Vehicle-Tracking-SHA1.git
2. Navigate to the project directory:
cd AI-Vehicle-Tracking-SHA1
3. Create a virtual environment:
python3 -m venv .venv
4. Activate the environment:
source .venv/bin/activate
5. Install the required libraries:
pip install -r requirements.txt
6. Place your traffic video inside the videos/ directory as traffic.mp4.
Run the Application
Start the main dashboard:
python3 dashboard.py
Future Improvements
* Real-time traffic monitoring using live camera streams.
* Improved vehicle classification and tracking accuracy.
* Advanced traffic density estimation.
* Vehicle speed estimation.
* Traffic analytics and reporting.
* Web-based dashboard integration.
Limitations
Vehicle detection and tracking accuracy may vary depending on video quality, lighting conditions, camera angle, and object occlusion.
Traffic density is currently estimated using a simplified approach and is not a calibrated real-world traffic measurement.
Author
Yaseminnr
AI | Computer Vision | Python | Robotics
 
⸻
 
This project was developed as a practical application of artificial intelligence and computer vision technologies in intelligent transportation systems.
