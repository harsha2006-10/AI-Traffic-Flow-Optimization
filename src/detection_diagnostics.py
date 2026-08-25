from ultralytics import YOLO
import cv2
from collections import Counter

# Load model
model = YOLO("yolo11n.pt")

video_path = "dataset/videos/traffic_01.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Could not open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("🔍 YOLO DETECTION DIAGNOSTICS")
print("=" * 45)
print(f"Video FPS    : {fps}")
print(f"Total Frames : {total_frames}")

# Vehicle classes
vehicle_classes = [2, 3, 5, 7]

class_names = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

class_counter = Counter()

total_detections = 0
frames_checked = 0
max_detections = 0

# Check every 30th frame
frame_number = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    if frame_number % 30 != 0:
        continue

    frames_checked += 1

    results = model(
        frame,
        classes=vehicle_classes,
        conf=0.20,
        imgsz=960,
        verbose=False
    )

    result = results[0]

    detection_count = len(result.boxes)

    total_detections += detection_count

    if detection_count > max_detections:
        max_detections = detection_count

    # Count individual classes
    if result.boxes.cls is not None:

        classes = result.boxes.cls.int().cpu().tolist()

        for class_id in classes:
            class_counter[class_id] += 1

cap.release()

print()
print("📊 RESULTS")
print("=" * 45)

average_detections = (
    total_detections / frames_checked
    if frames_checked > 0
    else 0
)

print(f"Frames checked       : {frames_checked}")
print(f"Average detections   : {average_detections:.2f}")
print(f"Maximum detections   : {max_detections}")

print()
print("🚗 VEHICLE TYPES")
print("=" * 45)

for class_id, name in class_names.items():

    count = class_counter.get(class_id, 0)

    print(f"{name:<15}: {count}")

print()
print("✅ Diagnostic analysis completed!")
