# interactive_projector_multiuser_fixed.py
# Improved multi-user gesture control with robust open palm and victory detection

import os
import warnings
import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import math
from collections import deque

# ================= CONFIG (BALANCED) =================
MAX_HANDS = 2
CLICK_DIST = 40
SMOOTHING = 5                 # moderate smoothing
STABILITY_THRESHOLD = 4
DOUBLE_CLICK_WINDOW = 0.4
PINCH_THRESHOLD = 28
CALIBRATION_FILE = "screen_calibration.npy"
ZOOM_THRESHOLD = 45
GESTURE_DELAY = 0.3
MIN_DET_CONF = 0.78
MIN_TRACK_CONF = 0.78
MAX_HISTORY = 4
SHOW_DEBUG = False

# Silence backend logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["GLOG_minloglevel"] = "2"
warnings.filterwarnings("ignore")

pyautogui.FAILSAFE = False

# ================= INIT =================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
screen_w, screen_h = pyautogui.size()
prev_positions = {}
prev_trigger_times = {}
index_tap_times = {}
pos_history = {}
zoom_ref = None

# ================= HELPERS =================
def open_camera(preferred_indices=(0,1,2,3)):
    for idx in preferred_indices:
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            time.sleep(0.3)
            if cap.isOpened():
                if SHOW_DEBUG: print(f"[DEBUG] Opened camera index {idx}")
                return cap
            else:
                cap.release()
        except Exception as e:
            if SHOW_DEBUG: print(f"[DEBUG] Camera {idx} failed: {e}")
    return None

def calibrate_projection_area(cap):
    print("Click 4 corners: TL→TR→BR→BL (press 'q' to abort)")
    points = []
    def click_event(event, x, y, flags, params):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            print("Point", len(points), points[-1])

    cv2.namedWindow("Calibrate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Calibrate", click_event)
    start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret: break
        disp = frame.copy()
        for p in points:
            cv2.circle(disp, p, 5, (0,255,0), -1)
        cv2.imshow("Calibrate", disp)
        key = cv2.waitKey(1) & 0xFF
        if len(points) == 4: break
        if key == ord('q'):
            cv2.destroyWindow("Calibrate")
            return None
        if time.time() - start > 120:
            print("Calibration timeout")
            cv2.destroyWindow("Calibrate")
            return None
    cv2.destroyWindow("Calibrate")
    src = np.array(points, dtype=np.float32)
    dst = np.array([[0,0],[screen_w,0],[screen_w,screen_h],[0,screen_h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    np.save(CALIBRATION_FILE, M)
    print("Calibration saved to", CALIBRATION_FILE)
    return M

def load_calibration():
    try:
        return np.load(CALIBRATION_FILE)
    except:
        return None

def map_to_screen(x, y, matrix):
    if matrix is None:
        return None
    try:
        pts = np.array([[[x, y]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(pts, matrix)[0][0]
        return int(np.clip(dst[0],0,screen_w-1)), int(np.clip(dst[1],0,screen_h-1))
    except:
        return None

def smooth_coords(history_deque, new_x, new_y):
    history_deque.append((new_x, new_y))
    if len(history_deque) > MAX_HISTORY:
        history_deque.popleft()
    avg_x = int(sum(p[0] for p in history_deque)/len(history_deque))
    avg_y = int(sum(p[1] for p in history_deque)/len(history_deque))
    return avg_x, avg_y

def finger_distance(lm1, lm2, w, h):
    return math.hypot((lm1.x - lm2.x) * w, (lm1.y - lm2.y) * h)

def finger_statuses(landmarks, hand_label):
    status = {}
    tips = {'THUMB':4, 'INDEX':8, 'MIDDLE':12, 'RING':16, 'PINKY':20}
    pips = {'THUMB':2, 'INDEX':6, 'MIDDLE':10, 'RING':14, 'PINKY':18}
    for finger in tips:
        tip = landmarks[tips[finger]]
        pip = landmarks[pips[finger]]
        try:
            if finger == 'THUMB':
                # more tolerant thumb detection
                status[finger] = abs(tip.x - pip.x) > 0.02
            else:
                status[finger] = tip.y < pip.y
        except:
            status[finger] = False
    return status

def detect_gesture(landmarks, hand_label, w, h):
    st = finger_statuses(landmarks, hand_label)
    thumb = landmarks[4]; index = landmarks[8]
    pinch_dist = finger_distance(thumb, index, w, h)
    
    if pinch_dist < PINCH_THRESHOLD:
        return "pinch"
    
    extended = sum(st[f] for f in st)
    
    if extended == 0:
        return "fist"
    if extended >= 4:  # open palm with tolerance
        return "open_palm"
    if st['THUMB'] and not any([st[f] for f in ['INDEX','MIDDLE','RING','PINKY']]):
        return "thumbs_up"
    if st['THUMB'] and landmarks[4].y > landmarks[2].y:
        return "thumbs_down"
    if st['INDEX'] and st['MIDDLE'] and sum(st[f] for f in ['RING','PINKY']) <= 1:
        return "victory"
    if st['INDEX'] and not any([st[f] for f in ['MIDDLE','RING','PINKY']]):
        return "point"
    
    return None

# ================= MAIN =================
def main():
    global zoom_ref
    print("Gesture Control — MULTI-USER BALANCED mode")

    cap = open_camera()
    if cap is None:
        print("ERROR: Could not open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    matrix = load_calibration()
    if matrix is None:
        print("No calibration found. Press 'c' to calibrate now, or any key to continue.")
        ret, frame = cap.read()
        if ret:
            cv2.imshow("Calibration Preview - press 'c' to calibrate", frame)
            k = cv2.waitKey(0) & 0xFF
            cv2.destroyWindow("Calibration Preview - press 'c' to calibrate")
            if k == ord('c'):
                matrix = calibrate_projection_area(cap)

    with mp_hands.Hands(max_num_hands=MAX_HANDS,
                        min_detection_confidence=MIN_DET_CONF,
                        min_tracking_confidence=MIN_TRACK_CONF) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: 
                time.sleep(0.05)
                continue
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                num_hands = len(results.multi_hand_landmarks)

                # two-hand zoom
                if num_hands == 2:
                    try:
                        l0 = results.multi_hand_landmarks[0].landmark
                        l1 = results.multi_hand_landmarks[1].landmark
                        d = finger_distance(l0[8], l1[8], w, h)
                        if zoom_ref is None:
                            zoom_ref = d
                        else:
                            if d - zoom_ref > ZOOM_THRESHOLD:
                                pyautogui.hotkey('ctrl', '+')
                                zoom_ref = d
                            elif zoom_ref - d > ZOOM_THRESHOLD:
                                pyautogui.hotkey('ctrl', '-')
                                zoom_ref = d
                        cv2.putText(frame, "ZOOM", (30,70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)
                    except:
                        zoom_ref = None

                chosen_hand_idx = 0
                try:
                    y0 = results.multi_hand_landmarks[0].landmark[8].y
                    y1 = results.multi_hand_landmarks[1].landmark[8].y if num_hands>1 else 1.0
                    chosen_hand_idx = 0 if y0 < y1 else 1
                except:
                    chosen_hand_idx = 0

                for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    hand_label = results.multi_handedness[i].classification[0].label
                    landmarks = hand_landmarks.landmark
                    idx = landmarks[8]

                    x_img, y_img = int(idx.x*w), int(idx.y*h)
                    mapped = map_to_screen(x_img, y_img, matrix)
                    if mapped is None:
                        scr_x = int((x_img/w)*screen_w)
                        scr_y = int((y_img/h)*screen_h)
                    else:
                        scr_x, scr_y = mapped

                    if hand_label not in pos_history:
                        pos_history[hand_label] = deque()

                    if i == chosen_hand_idx:
                        cur_x, cur_y = smooth_coords(pos_history[hand_label], scr_x, scr_y)
                        prev = prev_positions.get(hand_label, (cur_x, cur_y))
                        if abs(cur_x - prev[0]) < STABILITY_THRESHOLD and abs(cur_y - prev[1]) < STABILITY_THRESHOLD:
                            cur_x, cur_y = prev
                        prev_positions[hand_label] = (cur_x, cur_y)
                        pyautogui.moveTo(cur_x, cur_y)

                    # index tap click/double
                    index_tip = landmarks[8]; index_pip = landmarks[6]
                    was_up = prev_positions.get(f"{hand_label}_index_up", False)
                    is_up = index_tip.y < index_pip.y
                    now = time.time()
                    if not was_up and is_up:
                        last = index_tap_times.get(hand_label, 0)
                        if now - last <= DOUBLE_CLICK_WINDOW:
                            pyautogui.doubleClick()
                            index_tap_times[hand_label] = 0
                        else:
                            pyautogui.click()
                            index_tap_times[hand_label] = now
                    prev_positions[f"{hand_label}_index_up"] = is_up

                    # gestures
                    gesture = detect_gesture(landmarks, hand_label, w, h)
                    if gesture:
                        key = f"{hand_label}_{gesture}"
                        if now - prev_trigger_times.get(key, 0) > GESTURE_DELAY:
                            prev_trigger_times[key] = now
                            if gesture == "fist":
                                pyautogui.mouseDown()
                            elif gesture == "open_palm":
                                pyautogui.mouseUp()
                            elif gesture == "thumbs_up":
                                pyautogui.scroll(-250)
                            elif gesture == "thumbs_down":
                                pyautogui.scroll(250)
                            elif gesture == "victory":
                                pyautogui.press('right')
                            elif gesture == "pinch":
                                pyautogui.click(button='right')
                            cv2.putText(frame, gesture, (x_img, y_img-50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            else:
                zoom_ref = None

            cv2.imshow("Gesture Control (Balanced Multi-User)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()