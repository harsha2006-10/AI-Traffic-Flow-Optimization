# 🚦 AI-Powered Traffic Flow Optimization System

An AI-based traffic management system that analyzes traffic video,
detects and tracks vehicles, estimates traffic density, and dynamically
adjusts traffic-signal timing. The system compares a traditional
fixed-time signal strategy with an adaptive signal strategy using
estimated waiting time and vehicles served.

## 📌 Project Overview

Traditional traffic signals use fixed green-light durations even when
traffic density changes. This project demonstrates an adaptive approach
that uses traffic-video analysis to estimate traffic conditions and
dynamically select green-light duration.

### Key Features

-   🚗 Vehicle detection from traffic video
-   🔎 Vehicle tracking
-   📊 Traffic-density estimation
-   🚦 Congestion classification
-   🧠 Adaptive signal-time optimization
-   🧪 Fixed vs. adaptive traffic simulation
-   📈 Performance comparison
-   🎥 Processed vehicle-detection videos
-   🌐 Interactive Streamlit dashboard

## 🎯 Objectives

1.  Detect vehicles from traffic-camera/video input.
2.  Estimate traffic density.
3.  Classify traffic conditions.
4.  Dynamically determine signal green time.
5.  Simulate fixed and adaptive signal strategies.
6.  Compare estimated waiting time and vehicles served.
7.  Demonstrate the potential of adaptive signal control to reduce
    congestion.

## 🏗️ System Architecture

``` text
Traffic Video Input
        ↓
YOLO Vehicle Detection
        ↓
Vehicle Tracking
        ↓
Traffic Density Calculation
        ↓
Congestion Classification
        ↓
Adaptive Signal Optimization
        ↓
Traffic Signal Simulation
        ↓
Performance Evaluation
        ↓
Streamlit Dashboard
```

## ⚙️ Main Modules

### 1. Traffic Video Input

Traffic footage is used as the input for computer-vision analysis.

### 2. YOLO Vehicle Detection

A YOLO-based object-detection model identifies vehicles in video frames.

### 3. Vehicle Tracking

Detected vehicles are tracked across frames to estimate traffic flow and
reduce repeated counting.

### 4. Traffic Density Calculation

Vehicle detections are converted into a traffic-density measure. The
density is then used by the adaptive signal controller.

### 5. Congestion Classification

Traffic conditions are classified according to observed density, for
example:

``` text
Low Density       → Normal/short green time
Medium Density    → Increased green time
High Density      → Longer green time
```

### 6. Adaptive Signal Optimization

The adaptive controller changes green time according to observed traffic
conditions instead of always using one fixed duration.

### 7. Traffic Signal Simulation

Two strategies are compared:

**Fixed Signal** - Uses a constant green time. - Does not react to
traffic-density changes.

**AI Adaptive Signal** - Uses traffic information. - Dynamically adjusts
green time. - Attempts to reduce vehicle waiting time.

### 8. Performance Evaluation

The system compares: - Estimated waiting time - Vehicles served -
Waiting-time improvement percentage

## 📊 Example Simulation Results

  ---------------------------------------------------------------------------------------------
     Time   Traffic    Average   Fixed   Adaptive       Fixed    Adaptive      Fixed   Adaptive
      (s)   Density   Vehicles   Green Green Time   Estimated   Estimated   Vehicles   Vehicles
                                  Time                   Wait        Wait     Served     Served
  ------- --------- ---------- ------- ---------- ----------- ----------- ---------- ----------
        0       100       8.85      30         50      132.77       44.26          3          5

        5       100       8.75      30         50      131.20       43.73          3          5

       10       100       9.15      30         50      137.20       45.73          3          5

       15       100       9.96      30         50      149.40       49.80          3          5

       20       100      12.00      30         50      180.00       60.00          3          5
  ---------------------------------------------------------------------------------------------

### Overall Demonstration Performance

  Metric                     Fixed Signal   AI Adaptive Signal
  ------------------------ -------------- --------------------
  Estimated Waiting Time           146.11                48.70
  Vehicles Served                      15                   25

**Reported waiting-time improvement: 66.67%**

The adaptive strategy serves **25 vehicles compared with 15** for the
fixed strategy in this demonstration.

> Note: These are simulation results from the demonstrated scenario, not
> real-world traffic measurements.

## 🧰 Technology Stack

-   **Python** --- Core programming language
-   **YOLO / Ultralytics** --- Vehicle/object detection
-   **OpenCV** --- Video processing and computer vision
-   **Streamlit** --- Interactive web dashboard
-   **NumPy** --- Numerical computation
-   **Pandas** --- Data processing
-   **Machine Learning / Deep Learning** --- Traffic and vehicle
    analysis

## 📁 Suggested Project Structure

``` text
AI-Traffic-Flow-Optimization/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   └── yolo_model.pt
│
├── input/
│   └── traffic_video.mp4
│
├── output/
│   ├── vehicle_detection.mp4
│   └── processed_video.mp4
│
├── data/
│   └── simulation_data.csv
│
└── modules/
    ├── vehicle_detection.py
    ├── vehicle_tracking.py
    ├── traffic_density.py
    ├── signal_optimization.py
    └── simulation.py
```

Adjust the filenames above to match the actual repository.

## 💻 Installation

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AI-Traffic-Flow-Optimization
```

### 2. Create a virtual environment

**macOS / Linux**

``` bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**

``` bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

Typical dependencies include:

``` bash
pip install streamlit opencv-python ultralytics numpy pandas
```

## ▶️ Run the Application

Start the Streamlit dashboard:

``` bash
streamlit run app.py
```

Open:

``` text
http://localhost:8501
```

## 🖥️ Dashboard Sections

### Simulation Results

Shows time, traffic density, average vehicles, signal times, estimated
waiting times, and vehicles served.

### Project Performance

Displays: - Fixed Signal Wait - Adaptive Signal Wait - Waiting-Time
Improvement - Adaptive Vehicles Served

### Fixed vs Adaptive Signal Performance

Provides a direct comparison of the two signal-control approaches.

### AI Recommendation

The dashboard recommends the adaptive strategy when the simulation shows
a meaningful reduction in waiting time.

### AI Traffic Analysis Videos

Provides processed vehicle-detection video output for visual
verification.

### System Pipeline

The complete workflow is displayed as:

1.  Traffic Video Input
2.  YOLO Vehicle Detection
3.  Vehicle Tracking
4.  Traffic Density Calculation
5.  Congestion Classification
6.  Adaptive Signal Optimization
7.  Traffic Signal Simulation
8.  Performance Evaluation

## 🧠 Signal Optimization Logic

### Fixed-Time Strategy

``` text
Green Time = Constant
```

The signal does not react to traffic-density changes.

### Adaptive Strategy

``` text
Traffic Density
      ↓
Congestion Level
      ↓
Adaptive Green-Time Decision
      ↓
Traffic Simulation
```

For the demonstrated scenario:

``` text
Fixed Green Time     = 30 seconds
Adaptive Green Time  = 50 seconds
```

## 📐 Performance Metrics

### Estimated Waiting Time

Lower waiting time indicates better simulated traffic flow.

### Vehicles Served

The number of vehicles that pass through the simulated signal during the
observation period.

### Waiting-Time Improvement

``` text
Improvement (%) =
((Fixed Waiting Time - Adaptive Waiting Time)
 / Fixed Waiting Time) × 100
```

Using the demonstrated values:

``` text
Fixed Waiting Time     = 146.11
Adaptive Waiting Time  = 48.70

Improvement ≈ 66.67%
```

## 📚 Dataset and References

The project can use publicly available traffic-video and
vehicle-detection datasets, including datasets hosted on Kaggle and
other open traffic-data sources.

Relevant technologies and references: - YOLO / Ultralytics - OpenCV -
Streamlit - TensorFlow object-detection resources - Public traffic-video
datasets

Add the exact dataset URLs and model source used in the implementation
before final academic submission.

## 🧪 Testing and Evaluation

The system can be evaluated using:

1.  Vehicle detection accuracy
2.  Vehicle tracking consistency
3.  Traffic-density estimation
4.  Signal-time decisions
5.  Estimated waiting time
6.  Vehicles served
7.  Fixed vs. adaptive performance

For stronger evaluation, test multiple scenarios:

``` text
Low Traffic
     ↓
Medium Traffic
     ↓
High Traffic
     ↓
Very High Traffic
```

Use the same scenarios for both fixed and adaptive strategies for a fair
comparison.

## ⚠️ Limitations

-   Detection accuracy depends on video quality.
-   Lighting, weather, camera angle, and vehicle occlusion can affect
    detection.
-   Simulation results may differ from real-world traffic.
-   Real deployment requires traffic-controller hardware and safety
    mechanisms.
-   Real intersections involve multiple lanes, directions, pedestrians,
    emergency vehicles, and coordination between signals.

## 🚀 Future Enhancements

-   Real-time CCTV integration
-   Multi-lane and multi-intersection optimization
-   Emergency-vehicle priority
-   Pedestrian-aware signal control
-   Real-time traffic prediction
-   Reinforcement-learning-based signal optimization
-   Edge-device deployment
-   IoT traffic-signal integration
-   Cloud-based monitoring
-   Historical traffic analytics
-   Automatic congestion alerts
-   GPS/map integration

## 🎓 Academic Project Outcome

This project demonstrates how **computer vision, machine learning,
traffic-density analysis, and adaptive decision-making** can be combined
to develop an intelligent traffic-management prototype.

The central comparison is:

``` text
Traditional Fixed-Time Traffic Signal
                    VS
AI-Based Adaptive Traffic Signal
```

The demonstration shows that dynamically adjusting signal timing
according to traffic conditions can reduce simulated waiting time and
increase the number of vehicles served.

## 👨‍💻 Author

**Your Name**

-   GitHub: https://github.com/harsha2006-10/AI-Traffic-Flow-Optimization.git
-   LinkedIn: https://www.linkedin.com/in/harsha-vardhan-n-603092352/
-   Email: hvardhann03@gmail.com

## 📄 License

This project is intended for educational and academic purposes.

If third-party datasets, models, or libraries are used, follow their
respective licenses and attribution requirements.

## ⭐ Conclusion

The **AI-Powered Traffic Flow Optimization System** provides a practical
prototype for intelligent traffic-signal management.

The complete pipeline is:

**Vehicle Detection → Tracking → Density Analysis → Adaptive Signal
Control → Simulation → Performance Evaluation**

This demonstrates the potential of AI-based traffic optimization to
improve traffic flow and reduce vehicle waiting time.
