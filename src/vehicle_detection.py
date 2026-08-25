from ultralytics import YOLO
import cv2
import os
import torch


# ============================================================
# AI TRAFFIC FLOW OPTIMIZATION
# STEP 1: YOLO VEHICLE DETECTION
# ============================================================


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

INPUT_VIDEO = "dataset/videos/uploaded_traffic.mp4"

OUTPUT_VIDEO = "results/videos/vehicle_detection.mp4"


# ============================================================
# 2. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    "results/videos",
    exist_ok=True
)


# ============================================================
# 3. CHECK INPUT VIDEO
# ============================================================

if not os.path.exists(INPUT_VIDEO):

    print()
    print("=" * 60)
    print("❌ INPUT VIDEO NOT FOUND")
    print("=" * 60)
    print(f"Expected video: {INPUT_VIDEO}")
    print()
    print("Please upload a traffic video from the Streamlit dashboard.")
    print("=" * 60)

    raise SystemExit


# ============================================================
# 4. LOAD YOLO11 MODEL
# ============================================================

print()
print("=" * 60)
print("🤖 LOADING YOLO11 MODEL")
print("=" * 60)

try:

    model = YOLO("yolo11n.pt")

except Exception as e:

    print("❌ Could not load YOLO11 model.")
    print(f"Error: {e}")

    raise SystemExit


# ============================================================
# 5. SELECT DEVICE
# ============================================================

if torch.backends.mps.is_available():

    device = "mps"

    print("🍎 Device: Apple MPS")

elif torch.cuda.is_available():

    device = "cuda"

    print("🚀 Device: NVIDIA CUDA")

else:

    device = "cpu"

    print("💻 Device: CPU")


# ============================================================
# 6. OPEN INPUT VIDEO
# ============================================================

cap = cv2.VideoCapture(
    INPUT_VIDEO
)


if not cap.isOpened():

    print()
    print("❌ Could not open input video.")
    print(f"Video: {INPUT_VIDEO}")

    raise SystemExit


# ============================================================
# 7. VIDEO INFORMATION
# ============================================================

fps = cap.get(
    cv2.CAP_PROP_FPS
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

total_frames = int(
    cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )
)


# Protect against invalid FPS
if fps <= 0:

    fps = 30.0


# ============================================================
# 8. DISPLAY VIDEO INFORMATION
# ============================================================

print()
print("=" * 60)
print("🚦 YOLO VEHICLE DETECTION")
print("=" * 60)

print(f"📁 Input       : {INPUT_VIDEO}")
print(f"📐 Resolution  : {width} x {height}")
print(f"🎞️ FPS         : {fps:.2f}")
print(f"📊 Total Frames: {total_frames}")
print(f"🤖 Model       : YOLO11n")
print(f"⚙️ Device      : {device}")

print("=" * 60)


# ============================================================
# 9. OUTPUT VIDEO WRITER
# ============================================================

fourcc = cv2.VideoWriter_fourcc(
    *"mp4v"
)


out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)


if not out.isOpened():

    cap.release()

    print("❌ Could not create output video.")

    raise SystemExit


# ============================================================
# 10. VEHICLE CLASSES
# ============================================================

# COCO dataset classes:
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


# ============================================================
# 11. DETECTION SETTINGS
# ============================================================

CONFIDENCE = 0.30

IMAGE_SIZE = 640

FRAME_SKIP = 1


# ============================================================
# 12. DETECTION VARIABLES
# ============================================================

frame_number = 0

frames_analyzed = 0

total_vehicle_detections = 0

maximum_vehicles = 0


# ============================================================
# 13. START DETECTION
# ============================================================

print()
print("🔍 Starting YOLO vehicle detection...")
print("Please wait...")
print()


while True:

    ret, frame = cap.read()


    # --------------------------------------------------------
    # End of video
    # --------------------------------------------------------

    if not ret:

        break


    frame_number += 1


    # --------------------------------------------------------
    # Frame skipping
    # --------------------------------------------------------

    if FRAME_SKIP > 1:

        if frame_number % FRAME_SKIP != 0:

            out.write(frame)

            continue


    frames_analyzed += 1


    # ========================================================
    # YOLO DETECTION
    # ========================================================

    try:

        results = model.predict(

            source=frame,

            classes=VEHICLE_CLASSES,

            conf=CONFIDENCE,

            imgsz=IMAGE_SIZE,

            device=device,

            verbose=False

        )

    except Exception as e:

        print()
        print("❌ YOLO detection error:")
        print(e)

        break


    result = results[0]


    # ========================================================
    # COUNT VEHICLES
    # ========================================================

    current_vehicle_count = 0


    if result.boxes is not None:

        current_vehicle_count = len(
            result.boxes
        )


    total_vehicle_detections += (
        current_vehicle_count
    )


    if current_vehicle_count > maximum_vehicles:

        maximum_vehicles = (
            current_vehicle_count
        )


    # ========================================================
    # DRAW DETECTION RESULTS
    # ========================================================

    annotated_frame = result.plot()


    # ========================================================
    # ADD INFORMATION TO VIDEO
    # ========================================================

    cv2.rectangle(

        annotated_frame,

        (15, 15),

        (450, 145),

        (0, 0, 0),

        -1

    )


    cv2.putText(

        annotated_frame,

        f"Vehicle Count: {current_vehicle_count}",

        (30, 50),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.9,

        (0, 255, 0),

        2

    )


    cv2.putText(

        annotated_frame,

        f"Frame: {frame_number}/{total_frames}",

        (30, 85),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        (255, 255, 0),

        2

    )


    cv2.putText(

        annotated_frame,

        "YOLO11 Vehicle Detection",

        (30, 120),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2

    )


    # ========================================================
    # WRITE OUTPUT FRAME
    # ========================================================

    out.write(
        annotated_frame
    )


    # ========================================================
    # TERMINAL PROGRESS
    # ========================================================

    if frames_analyzed % 100 == 0:

        if total_frames > 0:

            progress = (

                frame_number
                /
                total_frames

            ) * 100

        else:

            progress = 0


        print(

            f"🔍 Detection: "
            f"{progress:.1f}% | "
            f"Frame {frame_number}/{total_frames} | "
            f"Vehicles: {current_vehicle_count}"

        )


# ============================================================
# 14. RELEASE RESOURCES
# ============================================================

cap.release()

out.release()


# ============================================================
# 15. FINAL RESULTS
# ============================================================

if frames_analyzed > 0:

    average_vehicles = (
        total_vehicle_detections
        /
        frames_analyzed
    )

else:

    average_vehicles = 0


print()
print("=" * 60)
print("✅ VEHICLE DETECTION COMPLETED!")
print("=" * 60)

print(
    f"🎞️ Total frames      : {total_frames}"
)

print(
    f"🔍 Frames analyzed   : {frames_analyzed}"
)

print(
    f"🚗 Average vehicles  : {average_vehicles:.2f}"
)

print(
    f"🚘 Maximum vehicles  : {maximum_vehicles}"
)

print(
    f"🤖 Device used       : {device}"
)

print(
    f"📁 Output            : {OUTPUT_VIDEO}"
)

print("=" * 60)