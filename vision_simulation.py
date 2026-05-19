from ultralytics import YOLO
import cv2
import pyttsx3
import time
import random

model = YOLO("yolov8n.pt")
money_model = YOLO("best.pt")

cap = cv2.VideoCapture(0)

last_spoken_time = 0
speak_interval = 3

def speak(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def estimate_distance(area):
    if area > 30000:
        return "1 meter"
    elif area > 50000:
        return "2 meters"
    elif area > 70000:
        return "3 meters"
    elif area > 15000:
        return "4 meters"
    else:
        return "5 meters"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    h, w, _ = frame.shape
    persons = []
    objects = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x = (x1 + x2) // 2
            area = (x2 - x1) * (y2 - y1)

            if center_x < w // 3:
                position = "left"
            elif center_x > 2 * w // 3:
                position = "right"
            else:
                position = "front"

            if label == "person":
                persons.append((position, area))
            else:
                objects.append((label, position, area))

    text = ""

    all_objects = persons + [(label, pos, area) for (label, pos, area) in objects]

    if all_objects:
        # Find nearest object (largest area)
        nearest = max(all_objects, key=lambda x: x[1] if len(x) == 2 else x[2])

        # Handle tuple formats
        if len(nearest) == 2:
            pos, area = nearest
            label = "person"
        else:
            label, pos, area = nearest

        dist = estimate_distance(area)

        if area > 70000:
            text = f"{label} very close, less than 1 meter on your {pos}"

        elif persons:
            count = len(persons)

            if count <= 2:
                nearest_person = max(persons, key=lambda x: x[1])
                pos, area = nearest_person
                dist = estimate_distance(area)

                options = [
                    f"Person is {dist} away on your {pos}",
                    f"Someone is {dist} away towards your {pos}",
                    f"Person detected {dist} away on your {pos}"
                ]
                text = random.choice(options)
            else:
                text = "Crowded area ahead, move carefully"

        elif objects:
            label, pos, area = max(objects, key=lambda x: x[2])
            dist = estimate_distance(area)

            text = f"{label} is {dist} away on your {pos}"

    current_time = time.time()

    if text and (current_time - last_spoken_time > speak_interval):
        print("Speaking:", text)
        speak(text)
        last_spoken_time = current_time

    annotated_frame = results[0].plot()
    cv2.imshow("VisionBeyond Assistive System", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()