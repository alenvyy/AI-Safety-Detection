from ultralytics import YOLO
import cv2
import time
import numpy
from typing import Any
ok_mapping = {
    0: "Helmet",
    1: "Gloves",
    2: "Vest",
    3: "Boots",
    4: "Goggles",
    6: "Person"
}

not_ok_mapping = {
    5: "No Vest",
    7: "No Helmet",
    8: "No Goggles",
    9: "No Gloves",
    10: "No Boots"
}

all_mapping = ok_mapping | not_ok_mapping

# Load the YOLOv11 model — you can use a pretrained model or a custom one
model = YOLO("runs/detect/train8/weights/best.pt")

# Set Video Capture
cap = cv2.VideoCapture(0)
cap.set(3, 896)
cap.set(4, 504)


# Used for limit fps
target_fps = 50
frame_time = 1 / target_fps

prev_time = 0


# Definitions
ICON_RADIUS = 40
ICON_GAP = 90


# Useful functions
def blend_png(png: cv2.Mat | numpy.ndarray[Any, numpy.dtype[numpy.integer[Any] | numpy.floating[Any]]], bg: cv2.Mat | numpy.ndarray[Any, numpy.dtype[numpy.integer[Any] | numpy.floating[Any]]], x: int, y: int):
    '''Blend PNG into the background'''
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
    
# While loop
while True:
    # Run detection on an image
    ret, frame = cap.read() # Get image from camera
    frame = cv2.flip(frame, 1)

    results = model.predict(frame, verbose=True)  # replace with your image file


    # Print detection results (bounding boxes, labels, confidence)
    confidences = {}
    for box in results[0].boxes:
        x1, y1, x2, y2 = [int(i) for i in box.xyxy[0].tolist()]
        conf = round(float(box.conf[0]), 2)
        classname = all_mapping[int(box.cls[0])]
        confidences[classname] = conf
        
    for index, classname in enumerate(list(confidences.keys())):
        # frame = cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        conf = confidences[classname]
        color = (0, 0, 255)
        if classname in ok_mapping.values():
            color = (0, 255, 0)

        # cv2.putText(frame, f"{classname}", (5, (40 + index * 40)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3, cv2.LINE_AA)
        
    googles = cv2.imread("./assets/googles.png", cv2.IMREAD_UNCHANGED)
    helmet = cv2.imread("./assets/helmet.png", cv2.IMREAD_UNCHANGED)
    boots = cv2.imread("./assets/boots.png", cv2.IMREAD_UNCHANGED)
    vest = cv2.imread("./assets/vest.png", cv2.IMREAD_UNCHANGED)
    gloves = cv2.imread("./assets/gloves.png", cv2.IMREAD_UNCHANGED)
    checkmark = cv2.imread("./assets/checkmark.png", cv2.IMREAD_UNCHANGED)
    crossmark = cv2.imread("./assets/crossmark.png", cv2.IMREAD_UNCHANGED)

    icons = {
        "Goggles": googles,
        "Helmet": helmet,
        "Boots": boots,
        "Vest": vest,
        "Gloves": gloves
    }
    
    if "Person" in confidences:
        for icon_index, icon_name in enumerate(list(icons.keys())):
            # Get the icon image data
            icon = icons[icon_name]

            # Set the position of the icon
            x, y = 50, 50 + (icon_index * ICON_GAP)

            # Set the center of position
            x_center, y_center = x - (icon.shape[0] // 2), y - (icon.shape[1] // 2)

            # Check if the label is active
            if icon_name in confidences:
                cv2.circle(frame, (x, y), ICON_RADIUS, (50, 255, 0), -1)
            else:
                cv2.circle(frame, (x, y), ICON_RADIUS, (50, 0, 255), -1)
            
            # Blend PNG icon
            blend_png(icon, frame, x_center, y_center)

    
    

    # Show the resulting frame
    cv2.imshow("Camera 60 FPS", frame)
    
    
    # Frame limiting
    current_time = time.time()
    elapsed_time = current_time - prev_time

    if elapsed_time < frame_time:
        time.sleep(frame_time - elapsed_time)

    prev_time = time.time()

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()