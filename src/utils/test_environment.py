import cv2
import torch
import mediapipe as mp
from ultralytics import YOLO
import numpy as np

print("OpenCV version:", cv2.__version__)
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

model = YOLO("yolov8n.pt")
print("YOLO model loaded successfully")

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
print("MediaPipe Pose initialized")

print("Environment setup successful!")
