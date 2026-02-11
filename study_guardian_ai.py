import cv2
import numpy as np
import pygame
import time
import imageio
from ultralytics import YOLO
from threading import Thread
import os

# --- CONFIG ---
CONFIDENCE_THRESHOLD = 0.6
ALERT_COOLDOWN = 3  # seconds
STUDY_TIMER_POS = (20, 30)
DISTRACTION_COUNTER_POS = (20, 70)
ALERT_TEXT = "PUT THE PHONE DOWN."
ALERT_TEXT_POS = (30, 60)
ALERT_TEXT_COLOR = (255, 255, 255)
ALERT_TEXT_BG = (200, 0, 0)
ALERT_TEXT_FONT_SCALE = 1.5
ALERT_TEXT_THICKNESS = 4
OVERLAY_ALPHA = 0.5
GIF_POS = (400, 100)
GIF_SIZE = (200, 200)
CAT_FACE_PATH = "cat_face.png"  # Save the cat face image from attachment as this file
CAT_FACE_SIZE = (180, 180)

# --- INITIALIZE ---
pygame.mixer.init()
pygame.init()

# Load warning sound
WARNING_SOUND_PATH = "warning.wav"  # Place a short warning sound in the same folder
try:
    warning_sound = pygame.mixer.Sound(WARNING_SOUND_PATH)
except Exception:
    warning_sound = None

# Load animated GIF
GIF_PATH = "angry.gif"  # Place an angry reaction GIF in the same folder
gif_frames = []
try:
    gif = imageio.mimread(GIF_PATH)
    for frame in gif:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGRA)
        gif_frames.append(frame)
except Exception:
    gif_frames = []


# Load cat face image (with alpha)
cat_face_img = None
if os.path.exists(CAT_FACE_PATH):
    cat_face_img = cv2.imread(CAT_FACE_PATH, cv2.IMREAD_UNCHANGED)
    if cat_face_img is not None:
        cat_face_img = cv2.resize(cat_face_img, CAT_FACE_SIZE)

# Load YOLOv8 model
model = YOLO('yolov8n.pt')

# --- STATE ---
last_alert_time = 0
alert_active = False
distraction_count = 0
start_time = time.time()
gif_frame_idx = 0

def play_warning_sound():
    if warning_sound:
        warning_sound.play()

def draw_study_timer(frame, elapsed):
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    timer_text = f"Study Time: {mins:02d}:{secs:02d}"
    cv2.putText(frame, timer_text, STUDY_TIMER_POS, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 200, 30), 2, cv2.LINE_AA)

def draw_distraction_counter(frame, count):
    text = f"Distractions: {count}"
    cv2.putText(frame, text, DISTRACTION_COUNTER_POS, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 30, 30), 2, cv2.LINE_AA)

def overlay_alert(frame):
    overlay = frame.copy()
    h, w = frame.shape[:2]
    cv2.rectangle(overlay, (0, 0), (w, h), ALERT_TEXT_BG, -1)
    cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1 - OVERLAY_ALPHA, 0, frame)
    # Always show alert text at the top
    cv2.putText(frame, ALERT_TEXT, ALERT_TEXT_POS, cv2.FONT_HERSHEY_DUPLEX, ALERT_TEXT_FONT_SCALE, ALERT_TEXT_COLOR, ALERT_TEXT_THICKNESS, cv2.LINE_AA)

def overlay_gif(frame, gif_frames, idx):
    if not gif_frames:
        return
    gif = gif_frames[idx % len(gif_frames)]
    gif = cv2.resize(gif, GIF_SIZE)
    x, y = GIF_POS
    h, w = gif.shape[:2]
    if frame.shape[0] < y + h or frame.shape[1] < x + w:
        return
    if gif.shape[2] == 4:
        alpha_gif = gif[..., 3] / 255.0
        for c in range(3):
            frame[y:y+h, x:x+w, c] = (1 - alpha_gif) * frame[y:y+h, x:x+w, c] + alpha_gif * gif[..., c]
    else:
        frame[y:y+h, x:x+w] = gif

# Overlay cat face emoji as a vertical strip along the right side
def overlay_cat_face_side(frame):
    if cat_face_img is None:
        return
    h, w = frame.shape[:2]
    # Resize cat face to span most of the frame height (e.g., 80%)
    strip_height = int(h * 0.8)
    strip_width = int(cat_face_img.shape[1] * (strip_height / cat_face_img.shape[0]))
    cat_strip = cv2.resize(cat_face_img, (strip_width, strip_height))
    # Place on right edge, centered vertically
    x = w - strip_width
    y = (h - strip_height) // 2
    x2 = min(w, x + strip_width)
    y2 = min(h, y + strip_height)
    cat_crop = cat_strip[0:(y2-y), 0:(x2-x)]
    if cat_crop.shape[2] == 4:
        alpha = cat_crop[..., 3] / 255.0
        for c in range(3):
            frame[y:y2, x:x2, c] = (1 - alpha) * frame[y:y2, x:x2, c] + alpha * cat_crop[..., c]

def detect_phone(results):
    # Also return the bounding box of the largest detected person (for cat face overlay)
    phone_found = False
    face_box = None
    max_area = 0
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.model.names[cls]
            if label == "cell phone" and conf > CONFIDENCE_THRESHOLD:
                phone_found = True
            if label == "person":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2-x1)*(y2-y1)
                if area > max_area:
                    max_area = area
                    face_box = (x1, y1, x2, y2)
    return phone_found, face_box

def main():
    global last_alert_time, alert_active, distraction_count, gif_frame_idx
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not found.")
        return
    fps = 0
    prev_time = time.time()
    sound_playing = False
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        elapsed = time.time() - start_time
        # YOLO detection
        results = model(frame, verbose=False)
        phone_found, face_box = detect_phone(results)
        now = time.time()
        # Alert logic
        if phone_found:
            if not alert_active and now - last_alert_time > ALERT_COOLDOWN:
                alert_active = True
                last_alert_time = now
                distraction_count += 1
                Thread(target=play_warning_sound).start()
                sound_playing = True
            else:
                alert_active = True
                # Play sound every ALERT_COOLDOWN seconds while phone is up
                if now - last_alert_time > ALERT_COOLDOWN:
                    Thread(target=play_warning_sound).start()
                    last_alert_time = now
        else:
            alert_active = False
            sound_playing = False
        # Draw overlays
        draw_study_timer(frame, elapsed)
        draw_distraction_counter(frame, distraction_count)
        if alert_active:
            overlay_alert(frame)
            overlay_gif(frame, gif_frames, gif_frame_idx)
            overlay_cat_face_side(frame)
            gif_frame_idx = (gif_frame_idx + 1) % max(1, len(gif_frames))
        # Aesthetic border
        cv2.rectangle(frame, (10, 10), (frame.shape[1]-10, frame.shape[0]-10), (80, 180, 200), 4)
        cv2.imshow("Study Guardian AI", frame)
        key = cv2.waitKey(30)
        if key == 27:
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
