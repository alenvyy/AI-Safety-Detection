import cv2
import imutils
import time
import datetime
import serial.tools.list_ports
import math
import pygame
from ultralytics import YOLO

# ================== ARDUINO SETUP ==================
ports = serial.tools.list_ports.comports()
serialInst = serial.Serial()
portsList = []

withMicro = input("Arduino plugged in [Y|N]:").upper()

if withMicro == "Y":
    commandList = ["open", "close"]
    for one in ports:
        portsList.append(str(one))
        print(str(one))

    com = input("Select COM Port for Arduino: ")

    for i in range(len(portsList)):
        if portsList[i].startswith("COM" + str(com)):
            use = "COM" + str(com)
            print("Using :", use)

    if use is None:
        print("ERROR: COM port not found. Exiting.")
        exit(1)

    serialInst.baudrate = 9600
    serialInst.port = use
    serialInst.open()
else:
    commandList = ["open", "close"]

# ================== YOLO SETUP ==================
model = YOLO("AIS2.pt")

# Resize icons (lebih besar agar sesuai 1080p)
icon_size = (220, 220)
Mask_0 = cv2.resize(cv2.imread('Mask_0.png'), icon_size)
Vest_0 = cv2.resize(cv2.imread('Vest_0.png'), icon_size)
Helmet_0 = cv2.resize(cv2.imread('Helmet_0.png'), icon_size)
People_0 = cv2.resize(cv2.imread('People_0.png'), icon_size)
Mitra = cv2.resize(cv2.imread('logomitra.png', cv2.IMREAD_UNCHANGED), (150, 150))  # pakai ukuran khusus

Mask_1 = cv2.resize(cv2.imread('Mask_1.png'), icon_size)
Vest_1 = cv2.resize(cv2.imread('Vest_1.png'), icon_size)
Helmet_1 = cv2.resize(cv2.imread('Helmet_1.png'), icon_size)
People_1 = cv2.resize(cv2.imread('People_1.png'), icon_size)

Mask_2 = cv2.resize(cv2.imread('Mask_2.png'), icon_size)
Vest_2 = cv2.resize(cv2.imread('Vest_2.png'), icon_size)
Helmet_2 = cv2.resize(cv2.imread('Helmet_2.png'), icon_size)
People_2 = cv2.resize(cv2.imread('People_2.png'), icon_size)

# ================== CAMERA SETUP ==================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
width = 1920
height = 1080
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

prev_time = 0
start_time = 0
serialWrite = False

if withMicro == "Y":
    serialInst.write(commandList[1].encode('utf-8'))

# ================== STATUS BOX FUNCTION ==================
def draw_status_box(img, status_text, color, datetime_text):
    h, w, _ = img.shape
    box_w = 400
    box_h = 80
    x1, y1 = w - box_w - 10, h - box_h - 10
    x2, y2 = w - 10, h - 10

    # Draw background
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), -1)

    # Status label
    cv2.putText(img, "Status :", (x1 + 10, y1 + 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(img, status_text, (x1 + 150, y1 + 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2)

    # Date & Time
    cv2.putText(img, datetime_text, (x1 + 10, y1 + 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

# ================== LOGO OVERLAY FUNCTION ==================
def overlay_logo(frame, logo, x_offset, y_offset):
    h, w = logo.shape[0], logo.shape[1]
    roi = frame[y_offset:y_offset+h, x_offset:x_offset+w]

    # Jika logo ada alpha channel (transparan PNG)
    if logo.shape[2] == 4:
        alpha_logo = logo[:, :, 3] / 255.0
        alpha_frame = 1.0 - alpha_logo

        for c in range(0, 3):
            roi[:, :, c] = (alpha_logo * logo[:, :, c] +
                            alpha_frame * roi[:, :, c])
    else:
        roi[:] = logo  # tanpa transparansi

    frame[y_offset:y_offset+h, x_offset:x_offset+w] = roi
    return frame

pygame.mixer.init()
pygame.mixer.music.load("granted.mp3")
            
# ================== MAIN LOOP ==================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = imutils.resize(frame, width=width, height=height)

    # Sidebar background (lebih lebar untuk 1080p)
    cv2.rectangle(frame, (0, 0), (250, height), (30, 30, 30), -1)

    results = model.track(frame, persist=True, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    ids = results[0].boxes.id.cpu().numpy().astype(int) if results[0].boxes.id is not None else []
    names = results[0].boxes.cls.cpu().numpy().astype(int)

    # ================== CEK FUNGSI ==================
    def cek_helm(number):
        if 0 in number: return 1
        elif 2 in number: return 2
        return 0

    def cek_mask(number):
        if 1 in number: return 1
        elif 3 in number: return 2
        return 0

    def cek_vest(number):
        if 7 in number: return 1
        elif 4 in number: return 2
        return 0

    def cek_person(number):
        if 5 in number: return 1
        return 0

    helm = cek_helm(names)
    mask = cek_mask(names)
    vest = cek_vest(names)
    person = cek_person(names)

    # ================== ICON OVERLAY ==================
    step = 250
    offset = 40
    if helm == 0: frame[offset:offset+220, 15:235] = Helmet_0
    elif helm == 1: frame[offset:offset+220, 15:235] = Helmet_1
    elif helm == 2: frame[offset:offset+220, 15:235] = Helmet_2

    if mask == 0: frame[offset+step:offset+step+220, 15:235] = Mask_0
    elif mask == 1: frame[offset+step:offset+step+220, 15:235] = Mask_1
    elif mask == 2: frame[offset+step:offset+step+220, 15:235] = Mask_2

    if vest == 0: frame[offset+step*2:offset+step*2+220, 15:235] = Vest_0
    elif vest == 1: frame[offset+step*2:offset+step*2+220, 15:235] = Vest_1
    elif vest == 2: frame[offset+step*2:offset+step*2+220, 15:235] = Vest_2

    if person == 0: frame[offset+step*3:offset+step*3+220, 15:235] = People_0
    elif person == 1: frame[offset+step*3:offset+step*3+220, 15:235] = People_1

    # ================== BOUNDING BOX ==================
    for box, id in zip(boxes, ids):
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 3)

    # ================== TIMER CONTROL ==================
    status = "denied"
    if helm == 1 and vest == 1 and mask == 1:
        if start_time == 0:
            start_time = time.time()
        elapsed = time.time() - start_time
        status = "process"
        if elapsed >= 3:
            status = "granted"
            if serialWrite == False:
                if withMicro == "Y":
                    serialInst.write(commandList[0].encode('utf-8'))
                pygame.mixer.music.play()
                serialWrite = True
    else:
        start_time = 0
        serialWrite = False

    # ================== FPS ==================
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}", (20, 35),
                cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 3)

    # ================== ACCESS STATUS BOX ==================
    now = datetime.datetime.now().strftime("%A, %d/%m/%Y %H:%M")
    if status == "granted":
        draw_status_box(frame, "Access Granted", (0, 255, 0), now)
        cv2.rectangle(frame, (8, 8), (frame.shape[1]-8, frame.shape[0]-8), (0, 255, 0), 6)
    elif status == "denied":
        draw_status_box(frame, "Access Denied", (0, 0, 255), now)
    elif status == "process":
        remaining = 3 - int(math.floor(elapsed)+1)
        draw_status_box(frame, f"Processing... {remaining+1}", (0, 255, 255), now)

    # ================== MITRA LOGO ==================
    frame_h, frame_w = frame.shape[:2]
    x_offset = frame_w - Mitra.shape[1] - 20  # pojok kanan atas
    y_offset = 20
    frame = overlay_logo(frame, Mitra, x_offset, y_offset)

    # ================== SHOW ==================
    cv2.imshow("Safety Gate AI", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
