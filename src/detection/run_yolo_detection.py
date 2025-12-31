import os
import cv2
from ultralytics import YOLO

# Paths
FRAMES_DIR = "data/frames"
OUTPUT_IMG_DIR = "data/detections/images"
OUTPUT_LABEL_DIR = "data/detections/labels"

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # nano model (fast)

# Process frames
frame_files = sorted(os.listdir(FRAMES_DIR))

for frame_name in frame_files:
    frame_path = os.path.join(FRAMES_DIR, frame_name)
    image = cv2.imread(frame_path)

    results = model(image, conf=0.4, verbose=False)

    for r in results:
        boxes = r.boxes

        label_file = os.path.join(
            OUTPUT_LABEL_DIR, frame_name.replace(".jpg", ".txt")
        )

        with open(label_file, "w") as f:
            for box in boxes:
                cls_id = int(box.cls[0])

                # Class 0 = person
                if cls_id == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])

                    # Draw bounding box
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        image,
                        f"Player {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

                    # Save detection data
                    f.write(f"{x1},{y1},{x2},{y2},{conf:.3f}\n")

    # Save output image
    output_img_path = os.path.join(OUTPUT_IMG_DIR, frame_name)
    cv2.imwrite(output_img_path, image)

print("Player detection completed!")
