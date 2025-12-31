import cv2
import os

# Paths
VIDEO_PATH = "data/raw_videos/sample_match.mp4"
OUTPUT_DIR = "data/frames"
TARGET_FPS = 10  # extract 10 frames per second

os.makedirs(OUTPUT_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

video_fps = cap.get(cv2.CAP_PROP_FPS)
frame_interval = int(video_fps // TARGET_FPS)

frame_count = 0
saved_count = 0

print(f"Video FPS: {video_fps}")
print(f"Extracting at {TARGET_FPS} FPS")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count % frame_interval == 0:
        frame_name = f"frame_{saved_count:06d}.jpg"
        frame_path = os.path.join(OUTPUT_DIR, frame_name)
        cv2.imwrite(frame_path, frame)
        saved_count += 1

    frame_count += 1

cap.release()

print(f"Done! Extracted {saved_count} frames.")
