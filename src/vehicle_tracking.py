# ============================================================
# AI TRAFFIC FLOW OPTIMIZATION
# STEP 2 - VEHICLE TRACKING
# ============================================================

import os
import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "yolo11n.pt"

# Prefer uploaded video if available
UPLOADED_VIDEO = "dataset/videos/uploaded_traffic.mp4"

# Default project video
DEFAULT_VIDEO = "dataset/videos/traffic.mp4"

# Output
OUTPUT_DIR = "results/videos"
OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    "vehicle_tracking.mp4"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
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
        "❌ No input traffic video found.\n"
        f"Checked:\n"
        f"1. {UPLOADED_VIDEO}\n"
        f"2. {DEFAULT_VIDEO}"
    )


# ============================================================
# LOAD YOLO MODEL
# ============================================================

print("=" * 60)

print("🚗 AI VEHICLE TRACKING")

print("=" * 60)

print()

print(f"🤖 Model       : {MODEL_PATH}")

print(f"🎥 Input       : {INPUT_VIDEO}")

print(f"📁 Output      : {OUTPUT_VIDEO}")

print()

print("🚗 Tracker     : ByteTrack")

print("=" * 60)


model = YOLO(
    MODEL_PATH
)


# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(
    INPUT_VIDEO
)


if not cap.isOpened():

    raise RuntimeError(
        f"❌ Could not open video: {INPUT_VIDEO}"
    )


# ============================================================
# VIDEO INFORMATION
# ============================================================

fps = cap.get(
    cv2.CAP_PROP_FPS
)

if fps <= 0:

    fps = 30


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

print(f"🎬 Total frames: {total_frames}")

print(f"⏱️ Duration    : {duration:.2f} seconds")

print()


# ============================================================
# VIDEO WRITER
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
# VEHICLE CLASSES
# ============================================================

# COCO vehicle classes
#
# 2  = car
# 3  = motorcycle
# 5  = bus
# 7  = truck

VEHICLE_CLASSES = [
    2,
    3,
    5,
    7
]


# ============================================================
# TRACKING VARIABLES
# ============================================================

frame_number = 0

vehicle_counts = []

unique_vehicle_ids = set()

max_vehicles = 0


# ============================================================
# PROGRESS SETTINGS
# ============================================================

progress_interval = max(
    1,
    total_frames // 100
)


# ============================================================
# MAIN TRACKING LOOP
# ============================================================

while True:

    success, frame = cap.read()


    if not success:

        break


    frame_number += 1


    # ========================================================
    # YOLO BYTE TRACK
    # ========================================================

    results = model.track(

        frame,

        persist=True,

        tracker="bytetrack.yaml",

        classes=VEHICLE_CLASSES,

        conf=0.25,

        verbose=False
    )


    # ========================================================
    # CURRENT VEHICLE COUNT
    # ========================================================

    current_vehicle_count = 0


    # ========================================================
    # PROCESS DETECTIONS
    # ========================================================

    if (
        results
        and
        len(results) > 0
    ):

        result = results[0]


        if result.boxes is not None:

            boxes = result.boxes


            # ------------------------------------------------
            # TRACK IDs
            # ------------------------------------------------

            if boxes.id is not None:

                track_ids = (
                    boxes.id
                    .cpu()
                    .numpy()
                    .astype(int)
                )

            else:

                track_ids = []


            # ------------------------------------------------
            # CLASS IDs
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
            # CONFIDENCE
            # ------------------------------------------------

            if boxes.conf is not None:

                confidences = (
                    boxes.conf
                    .cpu()
                    .numpy()
                )

            else:

                confidences = []


            # ------------------------------------------------
            # BOUNDING BOXES
            # ------------------------------------------------

            if boxes.xyxy is not None:

                coordinates = (
                    boxes.xyxy
                    .cpu()
                    .numpy()
                )

            else:

                coordinates = []


            # =================================================
            # DRAW TRACKING RESULTS
            # =================================================

            for index, box in enumerate(
                coordinates
            ):

                if index >= len(track_ids):

                    continue


                track_id = int(
                    track_ids[index]
                )


                class_id = (
                    int(class_ids[index])
                    if index < len(class_ids)
                    else -1
                )


                confidence = (
                    float(confidences[index])
                    if index < len(confidences)
                    else 0.0
                )


                # ------------------------------------------------
                # Bounding box
                # ------------------------------------------------

                x1, y1, x2, y2 = map(
                    int,
                    box
                )


                # ------------------------------------------------
                # Center point
                # ------------------------------------------------

                center_x = int(
                    (x1 + x2) / 2
                )

                center_y = int(
                    (y1 + y2) / 2
                )


                # ------------------------------------------------
                # Count vehicle
                # ------------------------------------------------

                current_vehicle_count += 1


                # ------------------------------------------------
                # Store unique ID
                # ------------------------------------------------

                unique_vehicle_ids.add(
                    track_id
                )


                # ------------------------------------------------
                # Vehicle class name
                # ------------------------------------------------

                class_names = {

                    2: "Car",

                    3: "Motorcycle",

                    5: "Bus",

                    7: "Truck"

                }


                vehicle_name = class_names.get(
                    class_id,
                    "Vehicle"
                )


                # ------------------------------------------------
                # Draw bounding box
                # ------------------------------------------------

                cv2.rectangle(

                    frame,

                    (x1, y1),

                    (x2, y2),

                    (0, 255, 0),

                    2
                )


                # ------------------------------------------------
                # Draw center point
                # ------------------------------------------------

                cv2.circle(

                    frame,

                    (center_x, center_y),

                    4,

                    (0, 0, 255),

                    -1
                )


                # ------------------------------------------------
                # Tracking label
                # ------------------------------------------------

                label = (

                    f"{vehicle_name} "
                    f"ID:{track_id} "
                    f"{confidence:.2f}"

                )


                # ------------------------------------------------
                # Label background
                # ------------------------------------------------

                (text_width, text_height), _ = (
                    cv2.getTextSize(

                        label,

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.5,

                        1
                    )
                )


                cv2.rectangle(

                    frame,

                    (
                        x1,
                        max(
                            0,
                            y1 - text_height - 10
                        )
                    ),

                    (
                        x1 + text_width + 6,
                        y1
                    ),

                    (0, 255, 0),

                    -1
                )


                # ------------------------------------------------
                # Label text
                # ------------------------------------------------

                cv2.putText(

                    frame,

                    label,

                    (
                        x1 + 3,
                        y1 - 5
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.5,

                    (0, 0, 0),

                    1,

                    cv2.LINE_AA
                )


    # ========================================================
    # UPDATE STATISTICS
    # ========================================================

    vehicle_counts.append(
        current_vehicle_count
    )


    max_vehicles = max(
        max_vehicles,
        current_vehicle_count
    )


    # ========================================================
    # DRAW INFORMATION PANEL
    # ========================================================

    overlay = frame.copy()


    cv2.rectangle(

        overlay,

        (10, 10),

        (420, 120),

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


    # --------------------------------------------------------
    # Frame number
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Current vehicles
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"Vehicles: {current_vehicle_count}",

        (25, 70),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2,

        cv2.LINE_AA
    )


    # --------------------------------------------------------
    # Unique vehicles
    # --------------------------------------------------------

    cv2.putText(

        frame,

        f"Unique IDs: {len(unique_vehicle_ids)}",

        (25, 100),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2,

        cv2.LINE_AA
    )


    # ========================================================
    # WRITE FRAME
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

            f"🚗 Tracking: "
            f"{progress:.1f}% | "
            f"Frame {frame_number}/{total_frames} | "
            f"Current vehicles: "
            f"{current_vehicle_count} | "
            f"Unique IDs: "
            f"{len(unique_vehicle_ids)}"

        )


# ============================================================
# RELEASE RESOURCES
# ============================================================

cap.release()

writer.release()


# ============================================================
# FINAL STATISTICS
# ============================================================

if vehicle_counts:

    average_vehicles = np.mean(
        vehicle_counts
    )

else:

    average_vehicles = 0


# ============================================================
# COMPLETION MESSAGE
# ============================================================

print()

print("=" * 60)

print("✅ VEHICLE TRACKING COMPLETED!")

print("=" * 60)

print()

print(
    f"🎞️ Total frames      : {total_frames}"
)

print(
    f"🔍 Frames analyzed   : {frame_number}"
)

print(
    f"🚗 Average vehicles  : "
    f"{average_vehicles:.2f}"
)

print(
    f"🚘 Maximum vehicles  : "
    f"{max_vehicles}"
)

print(
    f"🆔 Unique vehicles   : "
    f"{len(unique_vehicle_ids)}"
)

print(
    f"🔴 Tracker           : ByteTrack"
)

print(
    f"📁 Output            : "
    f"{OUTPUT_VIDEO}"
)

print()

print("=" * 60)