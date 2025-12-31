import cv2
import os
import json
import mediapipe as mp

# Paths
FRAMES_DIR = "data/frames"
OUTPUT_IMG_DIR = "data/poses/images"
OUTPUT_JSON_DIR = "data/poses/keypoints"

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)

# MediaPipe Pose setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False)

frame_files = sorted(os.listdir(FRAMES_DIR))

for frame_name in frame_files:
    frame_path = os.path.join(FRAMES_DIR, frame_name)
    image = cv2.imread(frame_path)

    if image is None:
        continue

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    keypoints = {}

    if result.pose_landmarks:
        for idx, lm in enumerate(result.pose_landmarks.landmark):
            keypoints[idx] = {
                "x": lm.x,
                "y": lm.y,
                "z": lm.z,
                "visibility": lm.visibility
            }

        # Draw skeleton
        mp_drawing.draw_landmarks(
            image,
            result.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    # Save pose image
    cv2.imwrite(
        os.path.join(OUTPUT_IMG_DIR, frame_name),
        image
    )

    # Save keypoints as JSON
    with open(
        os.path.join(OUTPUT_JSON_DIR, frame_name.replace(".jpg", ".json")),
        "w"
    ) as f:
        json.dump(keypoints, f, indent=2)

print("Day 5 completed: Pose estimation & skeleton extraction done.")
