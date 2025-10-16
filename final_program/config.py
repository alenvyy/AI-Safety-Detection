import cv2
import mediapipe as mp
from ultralytics import YOLO
import math
import collections
import numpy as np


# ==============================
# OPENCV CONFIGURATION
# ==============================

# ------------------
# Video Capture Settings
# ------------------
VIDEO_RESOLUTION = (896, 504) # The video resolutions in pixels

TARGET_VIDEO_FPS = 40 # Camera video FPS
VIDEO_FRAME_TIME = 1 / TARGET_VIDEO_FPS

prev_capture_time = 0

# ------------------
# User interface
# ------------------
ICON_RADIUS = 40
ICON_GAP = 90



# ==============================
# DROWSINESS DETECTION CONFIGURATION
# ==============================


# -------------------------
# AI Configuration
# -------------------------
EAR_THRESHOLD = 0.47        # jika EAR < threshold => mata "tertutup" (the higher this value, the more sensitive it detects drowsiness) [default: 0.4 - 0.45]
EAR_CONSEC_FRAMES = 10       # berapa frame berturut-turut (dengan FPS ~30 => ~0.5 s) -> gunakan timer di script (the lower this value, the more sensitive it detects drowsiness) [default: frame / 2]
EYE_CLOSED_SECONDS = 3.0    # jika mata tertutup lebih dari ini => ANTI-SLEEP trigger (the lower this value, the more sensitive it detects drowsiness) [default: 1 - 2]

PITCH_THRESHOLD_DEG = 30.0   # pitch (derajat) ke bawah => menunduk/lelah (the lower this value, the more sensitive it detects drowsiness) [default: 15-20]
PITCH_CONSEC_SECONDS = 2.5   # berapa detik berturut2 pitch melewati threshold => flag (the lower this value, the more sensitive it detect drowsiness) [default: 0.25 - 0.5]

MOVEMENT_WINDOW_SECONDS = 2  # window for checking face movement energy (the lower this value, the more sensitive it detects drowsiness) [default: 2 - 4]
MOVEMENT_THRESHOLD = 0.006   # threshold per-frame average landmark movement (the higher this value, the more sensitve it detects drowsiness) [default: 0.0001 - 0.0005]

MAX_FACES = 1  # focus to 1 face

DELAY_BETWEEN_TELEGRAM = 5 # wait 5 seconds before can send photo to telegram again

# -------------------------
# MediaPipe setup
# -------------------------
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(max_num_faces=MAX_FACES,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# Used landmark indices
# eye landmarks for EAR (approx)
LEFT_EYE = [33, 160, 158, 133, 153, 144]    # [left_right, left_top, left_top2, left_left, left_bottom2, left_bottom]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

# head pose points (2D points indices from mediapipe)
# We'll use nose tip, chin, left eye corner, right eye corner, mouth left, mouth right
HEAD_POSE_IDX = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "mouth_left": 61,
    "mouth_right": 291
}

# 3D model points for solvePnP (approximate generic face model, in mm)
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),        # nose tip
    (0.0, -63.6, -12.5),    # chin
    (-43.3, 32.7, -26.0),   # left eye outer
    (43.3, 32.7, -26.0),    # right eye outer
    (-28.9, -28.9, -20.0),  # mouth left
    (28.9, -28.9, -20.0)    # mouth right
], dtype=np.float64)


# ==============================
# SAFETY DETECTION CONFIGURATION
# ==============================


ok_mapping = {
    0: "Helmet",
    1: "Gloves",
    2: "Vest",
    3: "Boots",
    4: "Goggles"
}

not_ok_mapping = {
    5: "No Vest",
    7: "No Helmet",
    8: "No Goggles",
    9: "No Gloves",
    10: "No Boots"
}

all_mapping = ok_mapping | not_ok_mapping | {
    6: "Person"
}


# ==============================
# YOLO CONFIGURATION
# ==============================

# Load the YOLOv11 model — you can use a pretrained model or a custom one
safety_model = YOLO("runs/detect/train8/weights/best.pt")
face_model = YOLO("yolo11n-face-detection.pt")


# -------------------------
# Utility functions
# -------------------------
def euclidian(a, b):
    return math.dist((a.x, a.y), (b.x, b.y))

def compute_EAR(landmarks, eye_idx_list, image_w, image_h):
    # landmarks: mediapipe face landmark list
    # convert to normalized points
    pts = [landmarks[i] for i in eye_idx_list]
    # compute coordinates in pixel space for numeric stability (but relative values suffice)
    p = [(int(pt.x * image_w), int(pt.y * image_h)) for pt in pts]
    # indices: per list order: [left_right, top1, top2, left_left, bottom2, bottom1]
    # adapt formula: vertical distances average divided by horizontal distance
    A = math.dist(p[1], p[4])  # top1 - bottom2
    B = math.dist(p[2], p[5])  # top2 - bottom1
    C = math.dist(p[0], p[3])  # left-right horizontal
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

def get_face_landmark_by_index(landmarks, idx):
    return landmarks[idx]

def estimate_head_pose(landmarks, image_w, image_h):
    # Build 2D image points from mediapipe landmarks
    image_points = []
    for name, idx in HEAD_POSE_IDX.items():
        lm = landmarks[idx]
        image_points.append((lm.x * image_w, lm.y * image_h))
    image_points = np.array(image_points, dtype=np.float64)

    # camera matrix
    focal_length = image_w
    center = (image_w / 2, image_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4,1))  # assume no lens distortion

    # solvePnP
    success, rotation_vector, translation_vector = cv2.solvePnP(MODEL_POINTS, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    if not success:
        return None

    # convert rotation vector to Euler angles
    rmat, _ = cv2.Rodrigues(rotation_vector)
    proj_matrix = np.hstack((rmat, translation_vector))
    # decompose
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    pitch, yaw, roll = [float(e) for e in euler_angles]  # degrees
    return {'pitch': pitch, 'yaw': yaw, 'roll': roll, 'rvec': rotation_vector, 'tvec': translation_vector}

# -------------------------
# Frame & movement tracking
# -------------------------
movement_buffer = collections.deque()  # store landmark vectors over time
movement_timestamps = collections.deque()

def compute_movement_energy(current_landmarks, last_landmarks):
    # compute average normalized displacement across a subset of stable landmarks
    idxs = [1, 10, 152, 234, 454, 199, 61, 291]  # nose, forehead-ish, chin, left/right cheek, mouth corners (example)
    total = 0.0
    count = 0
    for i in idxs:
        a = current_landmarks[i]
        b = last_landmarks[i]
        dx = (a.x - b.x)
        dy = (a.y - b.y)
        # normalized by image diagonal implicitly (landmarks normalized), use absolute displacement
        total += math.hypot(dx, dy)
        count += 1
    return (total / count) if count>0 else 0.0