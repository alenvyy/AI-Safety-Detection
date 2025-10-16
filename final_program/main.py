import cv2
import time
import numpy
from typing import Any, Tuple
import threading
import config
import telegram_sender
import atexit

class SafetyDetectionResult:
    def __init__(self, label_code: int, confidences: float):
        self.label: str = config.all_mapping[label_code]
        self.confidences: float = confidences
        self.is_safe: bool = label_code in config.ok_mapping.keys()
        
        
# Useful functions
def blend_png(png: cv2.Mat | numpy.ndarray[Any, numpy.dtype[numpy.integer[Any] | numpy.floating[Any]]], bg: cv2.Mat | numpy.ndarray[Any, numpy.dtype[numpy.integer[Any] | numpy.floating[Any]]], x: int, y: int):
    # Split images to RGBA values
    b, g, r, a = cv2.split(png)
    
    # Transform to RGB image
    png_rgb = cv2.merge((b, g, r))

    # Get the alpha value as decimal (range from 0 - 1)
    alpha = a / 255.0

    # Get the height and the width of the png
    h, w = png_rgb.shape[:2]
    
    # Get the region of bg according to the position and size of png
    roi = bg[y:y+h, x:x+w]

    # Blend overlay with the bg
    for c in range(3):
        roi[:, :, c] = (1 - alpha) * roi[:, :, c] + alpha * png_rgb[:, :, c]

    # Put the result of the region to the position and size in the bg
    bg[y:y+h, x:x+w] = roi


# timers and state
eye_close_start = None
pitch_start = None
last_landmarks_for_movement = None
cap = cv2.VideoCapture(0)

def main():
    global cap
    
    last_time_telegram = 0
    previous_not_safe_detected = False

    cap.set(3, config.VIDEO_RESOLUTION[0])
    cap.set(4, config.VIDEO_RESOLUTION[1])

    # AI Functions
    def detect_drowsiness(raw_frame: cv2.Mat) -> bool | None:
        # Set global
        global pitch_start
        global last_landmarks_for_movement
        global eye_close_start

        # Copy the frame in order to not messing with the references
        frame = raw_frame.copy()
        
        # Get the image shape (width and height)
        image_h, image_w = frame.shape[:2]

        # Get the image RGB version
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        

        # Process the frame to get the detection results
        results = config.face_mesh.process(rgb)
        status_msgs = {}

        # If a face detected exists in the frame
        if results.multi_face_landmarks:

            # Get the landmarks from the 
            face_landmarks = results.multi_face_landmarks[0].landmark

            # Compute the EAR (Eye Aspect Ratio) from the landmarks
            left_ear = config.compute_EAR(face_landmarks, config.LEFT_EYE, image_w, image_h)
            right_ear = config.compute_EAR(face_landmarks, config.RIGHT_EYE, image_w, image_h)
            ear = (left_ear + right_ear) / 2.0

            # Eye closed timer logic
            now = time.time()
            print(ear)
            if ear < config.EAR_THRESHOLD:
                if eye_close_start is None:
                    eye_close_start = now
                else:
                    elapsed = now - eye_close_start
                    if elapsed >= config.EYE_CLOSED_SECONDS:
                        status_msgs[0] = ("MENGANTUK", (0,0,255))
            else:
                eye_close_start = None

            # --- Head pose (pitch) ---
            pose = config.estimate_head_pose(face_landmarks, image_w, image_h)
            if pose is not None:
                pitch = pose['pitch']
                yaw = pose['yaw']
                roll = pose['roll']
                # if pitch (positive = down depending on decomposition) > threshold
                # note: sign depends on decomposition; we check absolute direction for down (positive)
                if pitch < 0 and pitch > -(180-config.PITCH_THRESHOLD_DEG):
                    if pitch_start is None:
                        pitch_start = time.time()
                    else:
                        if time.time() - pitch_start >= config.PITCH_CONSEC_SECONDS:
                            status_msgs[1] = ("KEPALA MENUNDUK/LELAH", (0,165,255))
                else:
                    pitch_start = None

            # compute movement energy against last landmarks
            if last_landmarks_for_movement is not None:
                mv = config.compute_movement_energy(face_landmarks, last_landmarks_for_movement)
                
                # push to buffer with timestamp
                config.movement_buffer.append(mv)
                config.movement_timestamps.append(time.time())
                # drop old samples beyond window
                while config.movement_timestamps and (time.time() - config.movement_timestamps[0] > config.MOVEMENT_WINDOW_SECONDS):
                    config.movement_buffer.popleft()
                    config.movement_timestamps.popleft()

                # compute avg movement energy in window
                if config.movement_buffer:
                    avg_mv = sum(config.movement_buffer) / len(config.movement_buffer)
                else:
                    avg_mv = 0.0

                if avg_mv < config.MOVEMENT_THRESHOLD:
                    status_msgs[2] = ("KURANG EKSPRESI / KURANG FOKUS", (200,200,0))

            # update last landmarks
            last_landmarks_for_movement = face_landmarks

            # draw landmarks (overlay)
            config.mp_drawing.draw_landmarks(frame, results.multi_face_landmarks[0], config.mp_face_mesh.FACEMESH_TESSELATION,
                                        config.mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1),
                                        config.mp_drawing.DrawingSpec(color=(0,128,255), thickness=1, circle_radius=1))

            # Draw aggregated status messages
            y = 40
            for msg, color in status_msgs.values():
                cv2.putText(frame, msg, (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                y += 30


            cv2.imshow("Drowsiness Detection", frame)

            
            # If the indications of drowsiness is more than 2 (max 3)
            if len(status_msgs.keys()) >= 2 and 0 in status_msgs.keys():
                # Detected tired
                return True
            
            # If the indications of drowsiness is less than 2
            return False

        else:
            # If no face detected
            eye_close_start = None
            pitch_start = None
            return None

    def detect_safety(raw_frame: cv2.Mat) -> bool | None:
        # Get the copy of frame in order to prevent accidental edits
        frame = raw_frame.copy()
        
        # Get the prediction results
        results = config.safety_model.predict(frame, verbose=False)

        # Map detection results (labels and the confidence)
        detection_results: dict[str, SafetyDetectionResult] = {}
        for box in results[0].boxes:
            conf = round(float(box.conf[0]), 2)
            label = config.all_mapping[int(box.cls[0])]
            detection_results[label] = SafetyDetectionResult(int(box.cls[0]), conf)
            
        # for index, classname in enumerate(list(confidences.keys())):
        #     frame = cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        #     conf = confidences[classname]
        #     color = (0, 0, 255)
        #     if classname in config.ok_mapping.values():
        #         color = (0, 255, 0)

        #     cv2.putText(frame, f"{classname}", (5, (40 + index * 40)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3, cv2.LINE_AA)
        if "Person" in detection_results.keys():
            # If it detects not OK
            not_safe_list = [i for i in detection_results.keys() if (i in config.not_ok_mapping.values())]
            return len(not_safe_list) > 0
        else:
            return None
        
    def detect_faces(raw_frame: cv2.Mat) -> list[Tuple[int, int, int, int]]:
        # Copy the raw frame
        frame = raw_frame.copy()

        # Get the prediction results
        results = config.face_model.predict(frame, verbose=False)

        # Map detection results (labels and the confidence)
        detection_results: list[tuple[int]] = []
        for box in results[0].boxes:
            conf = round(float(box.conf[0]), 2)
            if conf < 0.4:
                continue

            x1, y1, x2, y2 = [int(i) for i in box.xyxy[0].tolist()]
            box = (x1, y1, x2, y2)
            detection_results.append(box)
            
        return detection_results
    

    # Load all of the used images for the icons
    googles = cv2.imread("./assets/googles.png", cv2.IMREAD_UNCHANGED)
    helmet = cv2.imread("./assets/helmet.png", cv2.IMREAD_UNCHANGED)
    boots = cv2.imread("./assets/boots.png", cv2.IMREAD_UNCHANGED)
    vest = cv2.imread("./assets/vest.png", cv2.IMREAD_UNCHANGED)
    gloves = cv2.imread("./assets/gloves.png", cv2.IMREAD_UNCHANGED)
            
    icons = {
        "Goggles": googles,
        "Helmet": helmet,
        "Boots": boots,
        "Vest": vest,
        "Gloves": gloves
    }
    
    # While loop
    while True:
        # Run detection on an image
        ret, raw_frame = cap.read() # Get image from camera
        
        # Flip the frame horizontally
        raw_frame = cv2.flip(raw_frame, 1)
        
        # Copy the raw frame
        frame = raw_frame.copy()
        
        # Check the capture image result
        if not ret:
            print("[ERROR] Gagal membaca frame dari kamera.")
            break

        # Detect faces
        faces = detect_faces(frame)
        
        # If there's face
        if len(faces) > 0:
            # If previously not detected safety error
            is_not_safe = detect_safety(frame)
            is_drowsiness = detect_drowsiness(frame)
            # print(is_drowsiness)

            # If detected not wearing safety equipment
            if is_not_safe:
                frame = cv2.putText(frame, "NOT SAFE DETECTED!", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
            # If detected tiredness or drowsiness
            if is_drowsiness:
                frame = cv2.putText(frame, "TIRED DETECTED!", (20, 80 if is_not_safe else 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
            # If the worker is currently not wearing safety equipment and tired
            if is_drowsiness and is_not_safe:
                # If the time is right (prevent spamming) and its the same face
                if time.time() - last_time_telegram > config.DELAY_BETWEEN_TELEGRAM and not previous_not_safe_detected:
                    # Send warning through telegram
                    print("[WARN] Send warning to telegram!")

                    # Run a function to send warning through telegram from different thread
                    t = threading.Thread(target=telegram_sender.send_warning, args=(raw_frame,), daemon=False)
                    t.start()

                    # Update the parameters to prevent spamming
                    last_time_telegram = time.time()
                    previous_not_safe_detected = True
                
            
            # Iterate each detected faces
            for face in faces:
                x1, y1, x2, y2 = face
                frame = cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 3)
                raw_frame = cv2.rectangle(raw_frame, (x1, y1), (x2, y2), (0, 0, 0), 3)

        else:
            if previous_not_safe_detected:
                print("[INFO] Ready to check the next person!")
                previous_not_safe_detected = False

        # Show the resulting frame
        cv2.imshow("Gandul Tergandul", frame)
        
        
        # Frame limiting
        current_time = time.time()
        elapsed_time = current_time - config.prev_capture_time

        if elapsed_time < config.VIDEO_FRAME_TIME:
            time.sleep(config.VIDEO_FRAME_TIME - elapsed_time)

        config.prev_capture_time = time.time()

        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    
def cleanup_function():
    global cap
    
    print("Performing cleanup task before exitting...")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    atexit.register(cleanup_function)
    print("Program running.")
    main()