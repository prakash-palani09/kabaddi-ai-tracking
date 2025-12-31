import cv2
import os
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Paths
FRAMES_DIR = "data/frames"
OUTPUT_DIR = "data/tracking"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Initialize DeepSORT tracker
tracker = DeepSort(
    max_age=60,
    n_init=5,
    max_cosine_distance=0.2
)

frame_files = sorted(os.listdir(FRAMES_DIR))

for frame_name in frame_files:
    frame_path = os.path.join(FRAMES_DIR, frame_name)
    frame = cv2.imread(frame_path)

    results = model(frame, conf=0.5, verbose=False)
    detections = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            if cls_id == 0:  # person class
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                box_area = (x2 - x1) * (y2 - y1)
                if box_area < 1500 or conf < 0.5:
                    continue

                detections.append(
                    ([x1, y1, x2 - x1, y2 - y1], conf, "player")
                )

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())

        cv2.rectangle(frame, (l, t), (r, b), (255, 0, 0), 2)
        cv2.putText(
            frame,
            f"ID {track_id}",
            (l, t - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    output_path = os.path.join(OUTPUT_DIR, frame_name)
    cv2.imwrite(output_path, frame)

print("Player tracking completed successfully!")
