"""
proxy_detection_mediapipe.py
Deteksi proxy: mengantuk (EAR), kepala menunduk (head pose), kurang ekspresi (movement energy)
Dependensi: mediapipe, opencv-python, numpy
Python >= 3.8 recommended
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import collections
import math
import telegram_sender
import threading

# -------------------------
# Konfigurasi (tweak di sini)
# -------------------------
EAR_THRESHOLD = 0.45        # jika EAR < threshold => mata "tertutup"
EAR_CONSEC_FRAMES = 5     # berapa frame berturut-turut (dengan FPS ~30 => ~0.5 s) -> gunakan timer di script
EYE_CLOSED_SECONDS = 2.0   # jika mata tertutup lebih dari ini => ANTI-SLEEP trigger

PITCH_THRESHOLD_DEG = 15.0   # pitch (derajat) ke bawah => menunduk/lelah
PITCH_CONSEC_SECONDS = 0.5   # berapa detik berturut2 pitch melewati threshold => flag

MOVEMENT_WINDOW_SECONDS = 0  # window untuk cek 'movement energy' (deteksi kurang ekspresi)
MOVEMENT_THRESHOLD = 0.01     # threshold per-frame average landmark movement (tweak)

MAX_FACES = 1  # fokus 1 wajah

DELAY_BETWEEN_TELEGRAM = 5 # tunggu 5 detik sebelum bisa mengirim data telegram lagi

# -------------------------
# MediaPipe setup
# -------------------------
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(max_num_faces=MAX_FACES,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# -------------------------
# Landmark indices yang dipakai
# (MediaPipe FaceMesh indices)
# -------------------------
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

def compute_movement_energy(current_landmarks, last_landmarks, image_w, image_h):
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

# -------------------------
# Main loop
# -------------------------
def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)

    fps_time = time.time()

    # timers and state
    eye_close_start = None
    pitch_start = None
    last_landmarks_for_movement = None

    last_time_telegram = 0

    print("Starting proxy detection. Tekan ESC untuk keluar.")
    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari kamera.")
            break
        image_h, image_w = raw_frame.shape[:2]
        rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
        frame = raw_frame.copy()

        results = face_mesh.process(rgb)
        status_msgs = []

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark

            # --- EAR (mata) ---
            left_ear = compute_EAR(face_landmarks, LEFT_EYE, image_w, image_h)
            right_ear = compute_EAR(face_landmarks, RIGHT_EYE, image_w, image_h)
            ear = (left_ear + right_ear) / 2.0

            # Eye closed timer logic
            now = time.time()
            if ear < EAR_THRESHOLD:
                if eye_close_start is None:
                    eye_close_start = now
                else:
                    elapsed = now - eye_close_start
                    if elapsed >= EYE_CLOSED_SECONDS:
                        status_msgs.append(("MENGANTUK", (0,0,255)))
            else:
                eye_close_start = None

            # draw EAR on frame
            cv2.putText(frame, f"EAR:{ear:.3f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # --- Head pose (pitch) ---
            pose = estimate_head_pose(face_landmarks, image_w, image_h)
            if pose is not None:
                pitch = pose['pitch']
                yaw = pose['yaw']
                roll = pose['roll']
                cv2.putText(frame, f"Pitch:{pitch:.1f}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                # cv2.putText(frame, f"Yawn:{yaw:.1f}", (10,120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                # if pitch (positive = down depending on decomposition) > threshold
                # note: sign depends on decomposition; we check absolute direction for down (positive)
                if pitch < 0 and pitch > -(180-PITCH_THRESHOLD_DEG):
                    if pitch_start is None:
                        pitch_start = time.time()
                    else:
                        if time.time() - pitch_start >= PITCH_CONSEC_SECONDS:
                            status_msgs.append(("KEPALA MENUNDUK/LELAH", (0,165,255)))
                else:
                    pitch_start = None

            # --- Movement / kurang ekspresi ---
            # compute movement energy against last landmarks
            if last_landmarks_for_movement is not None:
                mv = compute_movement_energy(face_landmarks, last_landmarks_for_movement, image_w, image_h)
                # push to buffer with timestamp
                movement_buffer.append(mv)
                movement_timestamps.append(time.time())
                # drop old samples beyond window
                while movement_timestamps and (time.time() - movement_timestamps[0] > MOVEMENT_WINDOW_SECONDS):
                    movement_buffer.popleft()
                    movement_timestamps.popleft()

                # compute avg movement energy in window
                if movement_buffer:
                    avg_mv = sum(movement_buffer) / len(movement_buffer)
                else:
                    avg_mv = 0.0

                print(avg_mv)
                cv2.putText(frame, f"MoveE:{avg_mv:.5f}", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240,240,240), 2)
                if avg_mv < MOVEMENT_THRESHOLD:
                    status_msgs.append(("KURANG EKSPRESI / KURANG FOKUS", (200,200,0)))
            # update last landmarks
            last_landmarks_for_movement = face_landmarks

            # draw landmarks (overlay)
            mp_drawing.draw_landmarks(frame, results.multi_face_landmarks[0], mp_face_mesh.FACEMESH_TESSELATION,
                                      mp_drawing.DrawingSpec(color=(0,255,255), thickness=1, circle_radius=1),
                                      mp_drawing.DrawingSpec(color=(0,128,255), thickness=1, circle_radius=1))

        else:
            # no face detected -> clear some timers maybe
            eye_close_start = None
            pitch_start = None
            # optionally show message
            cv2.putText(frame, "Wajah tidak terdeteksi", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        # Draw aggregated status messages
        y = 130
        for msg, color in status_msgs:
            cv2.putText(frame, msg, (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            y += 30

        # FPS
        cur_time = time.time()
        fps = 1.0 / (cur_time - fps_time) if (cur_time - fps_time) > 0 else 0.0
        fps_time = cur_time
        cv2.putText(frame, f"FPS:{int(fps)}", (image_w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        # Send telegram
        if(len(status_msgs) >= 2) and time.time() - last_time_telegram > DELAY_BETWEEN_TELEGRAM:
            print("Send warning to telegram!")
            t = threading.Thread(target=telegram_sender.send_warning, args=(raw_frame,), daemon=False)
            t.start()

            last_time_telegram = time.time()

        cv2.imshow("Proxy Detection (MediaPipe)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
