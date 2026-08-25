# ============================================================
# AI TRAFFIC FLOW OPTIMIZATION
# STEP 3 - TRAFFIC DENSITY ANALYSIS
# ============================================================

import os
import cv2
import csv
import numpy as np
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "yolo11n.pt"

# Uploaded video has priority
UPLOADED_VIDEO = "dataset/videos/uploaded_traffic.mp4"

# Default video
DEFAULT_VIDEO = "dataset/videos/traffic.mp4"

# Output directories
VIDEO_OUTPUT_DIR = "results/videos"
REPORT_OUTPUT_DIR = "results/reports"

# Output files
OUTPUT_VIDEO = os.path.join(
    VIDEO_OUTPUT_DIR,
    "traffic_density.mp4"
)

OUTPUT_CSV = os.path.join(
    REPORT_OUTPUT_DIR,
    "traffic_density.csv"
)


# ============================================================
# TRAFFIC CONFIGURATION
# ============================================================

# Approximate maximum number of vehicles
# considered as 100% road capacity.
#
# You can change this value later depending
# on the traffic scene.

ROAD_CAPACITY = 15


# YOLO confidence threshold
CONFIDENCE = 0.25


# Process every Nth frame for density analysis.
#
# 1 = every frame
# 2 = every second frame
# etc.
#
# We keep every frame so the generated video
# remains synchronized.

FRAME_SKIP = 1


# ============================================================
# VEHICLE CLASSES
# ============================================================

# COCO classes:
#
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

VEHICLE_CLASSES = [
    2,
    3,
    5,
    7
]


CLASS_NAMES = {

    2: "Car",

    3: "Motorcycle",

    5: "Bus",

    7: "Truck"

}


# ============================================================
# CREATE DIRECTORIES
# ============================================================

os.makedirs(
    VIDEO_OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    REPORT_OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# FIND INPUT VIDEO
# ============================================================

if os.path.exists(UPLOADED_VIDEO):

    INPUT_VIDEO = UPLOADED_VIDEO

elif os.path.exists(DEFAULT_VIDEO):

    INPUT_VIDEO = DEFAULT_VIDEO

else:

    raise FileNotFoundError(

        "❌ Traffic video not found.\n\n"

        f"Checked:\n"
        f"1. {UPLOADED_VIDEO}\n"
        f"2. {DEFAULT_VIDEO}"

    )


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 60)
print("📊 AI TRAFFIC DENSITY ANALYSIS")
print("=" * 60)

print()

print(f"🤖 Model       : {MODEL_PATH}")

print(f"🎥 Input       : {INPUT_VIDEO}")

print(f"📁 Video       : {OUTPUT_VIDEO}")

print(f"📄 CSV         : {OUTPUT_CSV}")

print(f"🚗 Capacity    : {ROAD_CAPACITY} vehicles")

print(f"🎯 Confidence  : {CONFIDENCE}")

print(f"⚙️ Frame Skip  : {FRAME_SKIP}")

print()

print("=" * 60)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("🤖 Loading YOLO model...")

model = YOLO(
    MODEL_PATH
)

print("✅ YOLO model loaded.")


# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(
    INPUT_VIDEO
)


if not cap.isOpened():

    raise RuntimeError(

        f"❌ Could not open video:\n"
        f"{INPUT_VIDEO}"

    )


# ============================================================
# VIDEO INFORMATION
# ============================================================

fps = cap.get(
    cv2.CAP_PROP_FPS
)

if fps <= 0:

    fps = 30.0


total_frames = int(
    cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )
)


width = int(
    cap.get(
        cv2.CAP_PROP_FRAME_WIDTH
    )
)


height = int(
    cap.get(
        cv2.CAP_PROP_FRAME_HEIGHT
    )
)


duration = (

    total_frames / fps

    if fps > 0

    else 0

)


print()

print(f"📐 Resolution  : {width} x {height}")

print(f"🎞️ FPS         : {fps:.2f}")

print(f"🎬 Frames      : {total_frames}")

print(f"⏱️ Duration    : {duration:.2f} seconds")

print()


# ============================================================
# CREATE VIDEO WRITER
# ============================================================

fourcc = cv2.VideoWriter_fourcc(
    *"mp4v"
)


writer = cv2.VideoWriter(

    OUTPUT_VIDEO,

    fourcc,

    fps,

    (width, height)

)


if not writer.isOpened():

    cap.release()

    raise RuntimeError(

        "❌ Could not create output video."

    )


# ============================================================
# CSV DATA STORAGE
# ============================================================

density_records = []


# ============================================================
# STATISTICS
# ============================================================

frame_number = 0

frames_analyzed = 0

vehicle_counts = []

density_values = []

maximum_vehicles = 0


# ============================================================
# PROGRESS
# ============================================================

progress_interval = max(

    1,

    total_frames // 100

)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = cap.read()


    if not success:

        break


    frame_number += 1


    # ========================================================
    # RUN YOLO DETECTION
    # ========================================================

    if (

        frame_number % FRAME_SKIP == 0

    ):

        results = model.predict(

            frame,

            classes=VEHICLE_CLASSES,

            conf=CONFIDENCE,

            verbose=False

        )


        # ====================================================
        # CURRENT VEHICLE COUNT
        # ====================================================

        vehicle_count = 0


        # ====================================================
        # DRAW DETECTIONS
        # ====================================================

        if (

            results

            and

            len(results) > 0

        ):

            result = results[0]


            if result.boxes is not None:

                boxes = result.boxes


                # ------------------------------------------------
                # Bounding boxes
                # ------------------------------------------------

                if boxes.xyxy is not None:

                    coordinates = (

                        boxes.xyxy
                        .cpu()
                        .numpy()

                    )

                else:

                    coordinates = []


                # ------------------------------------------------
                # Class IDs
                # ------------------------------------------------

                if boxes.cls is not None:

                    class_ids = (

                        boxes.cls
                        .cpu()
                        .numpy()
                        .astype(int)

                    )

                else:

                    class_ids = []


                # ------------------------------------------------
                # Confidence values
                # ------------------------------------------------

                if boxes.conf is not None:

                    confidences = (

                        boxes.conf
                        .cpu()
                        .numpy()

                    )

                else:

                    confidences = []


                # =================================================
                # PROCESS VEHICLES
                # =================================================

                for index, box in enumerate(

                    coordinates

                ):

                    vehicle_count += 1


                    # ------------------------------------------------
                    # Coordinates
                    # ------------------------------------------------

                    x1, y1, x2, y2 = map(

                        int,

                        box

                    )


                    # ------------------------------------------------
                    # Class
                    # ------------------------------------------------

                    if index < len(class_ids):

                        class_id = int(

                            class_ids[index]

                        )

                    else:

                        class_id = -1


                    # ------------------------------------------------
                    # Confidence
                    # ------------------------------------------------

                    if index < len(confidences):

                        confidence = float(

                            confidences[index]

                        )

                    else:

                        confidence = 0.0


                    vehicle_name = CLASS_NAMES.get(

                        class_id,

                        "Vehicle"

                    )


                    # =================================================
                    # DRAW BOUNDING BOX
                    # =================================================

                    cv2.rectangle(

                        frame,

                        (x1, y1),

                        (x2, y2),

                        (0, 255, 0),

                        2

                    )


                    # =================================================
                    # LABEL
                    # =================================================

                    label = (

                        f"{vehicle_name} "
                        f"{confidence:.2f}"

                    )


                    # =================================================
                    # LABEL SIZE
                    # =================================================

                    (

                        text_width,
                        text_height

                    ), _ = cv2.getTextSize(

                        label,

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.5,

                        1

                    )


                    # =================================================
                    # LABEL BACKGROUND
                    # =================================================

                    cv2.rectangle(

                        frame,

                        (

                            x1,

                            max(

                                0,

                                y1 - text_height - 8

                            )

                        ),

                        (

                            x1 + text_width + 6,

                            y1

                        ),

                        (0, 255, 0),

                        -1

                    )


                    # =================================================
                    # LABEL TEXT
                    # =================================================

                    cv2.putText(

                        frame,

                        label,

                        (

                            x1 + 3,

                            y1 - 4

                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.5,

                        (0, 0, 0),

                        1,

                        cv2.LINE_AA

                    )


        # ====================================================
        # TRAFFIC DENSITY
        # ====================================================

        density_percent = (

            vehicle_count

            /

            ROAD_CAPACITY

            *

            100

        )


        # Keep between 0 and 100

        density_percent = min(

            100.0,

            max(

                0.0,

                density_percent

            )

        )


        # ====================================================
        # CONGESTION CLASSIFICATION
        # ====================================================

        if density_percent < 33:

            congestion = "LOW"

        elif density_percent < 66:

            congestion = "MEDIUM"

        else:

            congestion = "HIGH"


        # ====================================================
        # TIME
        # ====================================================

        time_seconds = (

            frame_number / fps

        )


        # ====================================================
        # SAVE DATA
        # ====================================================

        density_records.append({

            "Frame": frame_number,

            "Time_Seconds": round(

                time_seconds,

                2

            ),

            "Vehicle_Count": vehicle_count,

            "Density_Percent": round(

                density_percent,

                2

            ),

            "Congestion_Level": congestion

        })


        # ====================================================
        # STATISTICS
        # ====================================================

        vehicle_counts.append(

            vehicle_count

        )


        density_values.append(

            density_percent

        )


        maximum_vehicles = max(

            maximum_vehicles,

            vehicle_count

        )


        frames_analyzed += 1


    else:

        # For skipped frames use the latest
        # known density values.

        if density_records:

            latest = density_records[-1]

            vehicle_count = latest[

                "Vehicle_Count"

            ]

            density_percent = latest[

                "Density_Percent"

            ]

            congestion = latest[

                "Congestion_Level"

            ]

        else:

            vehicle_count = 0

            density_percent = 0

            congestion = "LOW"


    # ========================================================
    # INFORMATION PANEL
    # ========================================================

    overlay = frame.copy()


    cv2.rectangle(

        overlay,

        (10, 10),

        (450, 155),

        (0, 0, 0),

        -1

    )


    frame = cv2.addWeighted(

        overlay,

        0.65,

        frame,

        0.35,

        0

    )


    # ========================================================
    # FRAME
    # ========================================================

    cv2.putText(

        frame,

        f"Frame: {frame_number}/{total_frames}",

        (25, 40),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2,

        cv2.LINE_AA

    )


    # ========================================================
    # VEHICLES
    # ========================================================

    cv2.putText(

        frame,

        f"Vehicles: {vehicle_count}",

        (25, 70),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2,

        cv2.LINE_AA

    )


    # ========================================================
    # DENSITY
    # ========================================================

    cv2.putText(

        frame,

        f"Density: {density_percent:.1f}%",

        (25, 100),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2,

        cv2.LINE_AA

    )


    # ========================================================
    # CONGESTION
    # ========================================================

    cv2.putText(

        frame,

        f"Status: {congestion}",

        (25, 130),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2,

        cv2.LINE_AA

    )


    # ========================================================
    # WRITE OUTPUT FRAME
    # ========================================================

    writer.write(

        frame

    )


    # ========================================================
    # TERMINAL PROGRESS
    # ========================================================

    if (

        frame_number % progress_interval == 0

        or

        frame_number == total_frames

    ):

        progress = (

            frame_number

            /

            total_frames

            *

            100

            if total_frames > 0

            else 0

        )


        print(

            f"📊 Density: "
            f"{progress:.1f}% | "
            f"Frame {frame_number}/{total_frames} | "
            f"Vehicles: {vehicle_count} | "
            f"Density: {density_percent:.1f}% | "
            f"Status: {congestion}"

        )


# ============================================================
# RELEASE RESOURCES
# ============================================================

cap.release()

writer.release()


# ============================================================
# SAVE CSV
# ============================================================

if density_records:

    fieldnames = [

        "Frame",

        "Time_Seconds",

        "Vehicle_Count",

        "Density_Percent",

        "Congestion_Level"

    ]


    with open(

        OUTPUT_CSV,

        "w",

        newline="",

        encoding="utf-8"

    ) as csv_file:

        csv_writer = csv.DictWriter(

            csv_file,

            fieldnames=fieldnames

        )


        csv_writer.writeheader()


        csv_writer.writerows(

            density_records

        )


# ============================================================
# FINAL STATISTICS
# ============================================================

if vehicle_counts:

    average_vehicles = np.mean(

        vehicle_counts

    )

else:

    average_vehicles = 0


if density_values:

    average_density = np.mean(

        density_values

    )

    maximum_density = np.max(

        density_values

    )

else:

    average_density = 0

    maximum_density = 0


# ============================================================
# CONGESTION WINDOW COUNTS
# ============================================================

low_windows = 0

medium_windows = 0

high_windows = 0


for record in density_records:

    level = record[

        "Congestion_Level"

    ]


    if level == "LOW":

        low_windows += 1

    elif level == "MEDIUM":

        medium_windows += 1

    elif level == "HIGH":

        high_windows += 1


# ============================================================
# COMPLETION MESSAGE
# ============================================================

print()

print("=" * 60)

print("✅ TRAFFIC DENSITY ANALYSIS COMPLETED")

print("=" * 60)

print()

print(

    f"🎞️ Frames analyzed     : "
    f"{frames_analyzed}"

)

print(

    f"🚗 Average vehicles    : "
    f"{average_vehicles:.2f}"

)

print(

    f"🚘 Maximum vehicles    : "
    f"{maximum_vehicles}"

)

print(

    f"📊 Average density     : "
    f"{average_density:.2f}%"

)

print(

    f"📈 Maximum density     : "
    f"{maximum_density:.2f}%"

)

print()

print("🚦 CONGESTION WINDOWS")

print("-" * 40)

print(

    f"🟢 LOW                 : "
    f"{low_windows}"

)

print(

    f"🟡 MEDIUM              : "
    f"{medium_windows}"

)

print(

    f"🔴 HIGH                : "
    f"{high_windows}"

)

print()

print(

    f"🎥 Video               : "
    f"{OUTPUT_VIDEO}"

)

print(

    f"📄 CSV                 : "
    f"{OUTPUT_CSV}"

)

print()

print("=" * 60)