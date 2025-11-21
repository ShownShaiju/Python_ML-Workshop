"""
sign_translator_full.py
Real, motion-aware one-hand + two-hand sign-to-text translator with:
 - real-ish ASL/ISL signs (HELLO, THANK YOU, YES, NO, LOVE YOU, HELP, STOP, END, HERE, OK, SMALL)
 - motion history (for wave / outward motion / nodding)
 - two-hand detections (HELP, STOP, END)
 - sentence buffer with hold-to-commit and END finalizer
 - TTS on finalized sentence (pyttsx3)
 - CSV logging with timestamp
 - Clean UI overlays

Usage:
    python sign_translator_full.py

Requirements:
    pip install mediapipe opencv-python numpy pyttsx3
"""

import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque, Counter
import csv
import threading
import pyttsx3
from datetime import datetime
import os

# -------------------------
# CONFIG
# -------------------------
DETECTION_CONF = 0.7
TRACKING_CONF = 0.5
MAX_HANDS = 2
BUFFER_LEN = 9               # smoothing buffer length
WORD_HOLD_TIME = 0.7         # seconds to commit a word
MOTION_HISTORY_LEN = 12      # frames of motion history per hand
PINCH_THRESHOLD = 40         # pixels for thumb-index pinch
OK_THRESHOLD = 45
WAVE_AMPLITUDE = 25          # px
NOD_AMPLITUDE = 20           # px

LOG_CSV = "sign_log.csv"

# UI
FONT = cv2.FONT_HERSHEY_SIMPLEX
SENTENCE_COLOR = (0, 255, 150)
PRED_COLOR = (255, 255, 255)
HOLD_COLOR = (0, 165, 255)
BG_COLOR = (0, 0, 0)

# TTS engine (runs in a thread)
tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 160)


# -------------------------
# HELPERS
# -------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=MAX_HANDS,
    min_detection_confidence=DETECTION_CONF,
    min_tracking_confidence=TRACKING_CONF
)

def landmark_np(lm, w, h):
    return np.array([lm.x * w, lm.y * h, lm.z * max(w, h)], dtype=np.float32)

def fingers_status(hand_lm, img_w, img_h):
    lm = [landmark_np(l, img_w, img_h) for l in hand_lm.landmark]
    status = {}
    tips = {"thumb":4, "index":8, "middle":12, "ring":16, "pinky":20}
    pip  = {"thumb":2, "index":6, "middle":10, "ring":14, "pinky":18}

    for f in ["index","middle","ring","pinky"]:
        status[f] = lm[tips[f]][1] < lm[pip[f]][1]  # tip above pip -> extended

    # thumb heuristic: compares tip to mcp on x-axis
    thumb_tip_x = lm[4][0]
    thumb_ip_x = lm[2][0]
    thumb_mcp_x = lm[1][0]
    status["thumb"] = abs(thumb_tip_x - thumb_mcp_x) > abs(thumb_ip_x - thumb_mcp_x) + 10

    status["lm"] = lm
    status["wrist"] = lm[0]
    return status

def distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def is_fist(s):
    return (not s["thumb"] and not s["index"] and not s["middle"] and not s["ring"] and not s["pinky"])

def speak_async(text):
    def _speak(t):
        try:
            tts_engine.say(t)
            tts_engine.runAndWait()
        except Exception:
            pass
    thr = threading.Thread(target=_speak, args=(text,), daemon=True)
    thr.start()

def log_sentence(sentence_text):
    header = ["timestamp", "sentence"]
    exists = os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(header)
        writer.writerow([datetime.now().isoformat(), sentence_text])


# -------------------------
# GESTURE PREDICTION (per-hand, motion-aware)
# -------------------------
def predict_hand_gesture(s, motion_deque, frame_h):
    """
    s: fingers_status dict for a single hand
    motion_deque: deque of wrist coords for that hand
    frame_h: frame height for face-proximity heuristics
    returns: gesture string or None
    """
    lm = s["lm"]
    wrist = s["wrist"]
    motion_deque.append(wrist)

    thumb, idx, mid, ring, pink = s["thumb"], s["index"], s["middle"], s["ring"], s["pinky"]

    # OPEN PALM (possible HELLO or THANK YOU depending motion / position)
    if thumb and idx and mid and ring and pink:
        # tiny wave (side-to-side) -> HELLO
        if len(motion_deque) >= 6:
            dx = motion_deque[-1][0] - motion_deque[-4][0]
            if abs(dx) > WAVE_AMPLITUDE:
                return "HELLO"

        # palm near face (upper third) + outward motion -> THANK YOU
        if wrist[1] < frame_h * 0.45:
            if len(motion_deque) >= 6:
                dy = motion_deque[-1][1] - motion_deque[-4][1]
                # moving away from face (downwards in image coords usually)
                if dy > 12:
                    return "THANK YOU"
        # else: generic OPEN (we won't commit OPEN as a word)
        return "OPEN"

    # FIST -> YES (with nodding motion) or NO (if static)
    if is_fist(s):
        if len(motion_deque) >= 6:
            dy = motion_deque[-1][1] - motion_deque[-4][1]
            if abs(dy) > NOD_AMPLITUDE:
                return "YES"
        return "FIST"

    # INDEX+MIDDLE extended -> possible NO (pinch toward thumb)
    if idx and mid and not ring and not pink:
        # check distance between index tip and thumb tip
        if distance(lm[4][:2], lm[8][:2]) < PINCH_THRESHOLD:
            return "NO"

    # ILY (I LOVE YOU) -> thumb + index + pinky
    if thumb and idx and not mid and not ring and pink:
        return "LOVE YOU"

    # POINT -> HERE
    if idx and not mid and not ring and not pink:
        return "HERE"

    # PINCH (thumb+index close) -> SMALL
    if thumb and idx and distance(lm[4][:2], lm[8][:2]) < PINCH_THRESHOLD:
        return "SMALL"

    # OK (thumb touching index with some others relaxed)
    if thumb and idx and distance(lm[4][:2], lm[8][:2]) < OK_THRESHOLD:
        return "OK"

    # default
    return None


# -------------------------
# MAIN APP
# -------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Webcam not found. Use a camera and try again.")

    # motion history per hand (use deques)
    motion_histories = [deque(maxlen=MOTION_HISTORY_LEN), deque(maxlen=MOTION_HISTORY_LEN)]
    # smoothing buffer for majority vote
    pred_buffer = deque(maxlen=BUFFER_LEN)

    # sentence builder
    sentence = []
    word_last = None
    word_start_time = None

    last_display = ""
    last_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            h, w, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands_detector.process(frame_rgb)

            current_pred = None
            single_preds = []

            if results.multi_hand_landmarks:
                # draw and collect per-hand predictions
                num_hands = len(results.multi_hand_landmarks)
                hand_statuses = []

                for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    s = fingers_status(hand_landmarks, w, h)
                    hand_statuses.append(s)

                    # choose motion deque for this hand (0 or 1)
                    motion_deque = motion_histories[i % 2]
                    pred = predict_hand_gesture(s, motion_deque, h)
                    single_preds.append(pred)

                    # small label near wrist
                    wx, wy = int(s["wrist"][0]), int(s["wrist"][1])
                    if pred:
                        cv2.putText(frame, pred, (wx, max(20, wy - 20)), FONT, 0.6, (255,255,255), 2, cv2.LINE_AA)

                # TWO-HAND logic
                if len(hand_statuses) == 2:
                    s1, s2 = hand_statuses[0], hand_statuses[1]
                    # HELP: fist on open palm (one fist + one open hand)
                    if (is_fist(s1) and (s2["thumb"] and s2["index"] and s2["middle"] and s2["ring"] and s2["pinky"])) or \
                       (is_fist(s2) and (s1["thumb"] and s1["index"] and s1["middle"] and s1["ring"] and s1["pinky"])):
                        current_pred = "HELP"
                    # STOP: both palms open (facing each other approximate)
                    elif all([s1["thumb"], s1["index"], s1["middle"], s1["ring"], s1["pinky"]]) and \
                         all([s2["thumb"], s2["index"], s2["middle"], s2["ring"], s2["pinky"]]):
                        current_pred = "STOP"
                    # END: two fists together
                    elif is_fist(s1) and is_fist(s2):
                        current_pred = "END"
                    else:
                        # fallback: prefer a non-None single prediction
                        current_pred = single_preds[0] or single_preds[1]
                else:
                    # single-hand fallback
                    current_pred = single_preds[0] if single_preds else None

            else:
                # no hands seen: append None for smoothing
                current_pred = None

            # smoothing majority vote
            pred_buffer.append(current_pred)
            votes = [p for p in pred_buffer if p]
            majority = Counter(votes).most_common(1)[0][0] if votes else None

            # ---------- Sentence building logic ----------
            mapping = {
                "HELLO": "HELLO",
                "THANK YOU": "THANK YOU",
                "YES": "YES",
                "NO": "NO",
                "HELP": "HELP",
                "STOP": "STOP",
                "LOVE YOU": "LOVE YOU",
                "HERE": "HERE",
                "OK": "OK",
                "SMALL": "SMALL",
                "END": "END"
            }

            current_word = mapping.get(majority, None)

            # visual hold indicator calculation
            hold_indicator = False
            if current_word == word_last and word_start_time:
                elapsed = time.time() - word_start_time
                if elapsed >= WORD_HOLD_TIME * 0.6 and elapsed < WORD_HOLD_TIME:
                    hold_indicator = True

            # commit logic
            if current_word == word_last:
                if word_start_time and (time.time() - word_start_time >= WORD_HOLD_TIME):
                    # commit word (unless it's the END finalizer)
                    if current_word and current_word != "END":
                        # auto grammar tweaks
                        if current_word == "HERE":
                            sentence.append("HERE")
                            sentence.append("IS")
                        elif current_word == "LOVE YOU":
                            sentence.append("LOVE YOU")
                        else:
                            sentence.append(current_word)

                    # finalize on END
                    if current_word == "END":
                        if len(sentence) > 0:
                            final = " ".join(sentence)
                            print("\nFINAL SENTENCE:", final)
                            # TTS speak and log
                            try:
                                speak_async(final)
                            except Exception:
                                pass
                            try:
                                log_sentence(final)
                            except Exception:
                                pass
                            # Display a transient big banner (handled in UI)
                            sentence.clear()

                    word_last = None
                    word_start_time = None
            else:
                if current_word:
                    word_last = current_word
                    word_start_time = time.time()
                else:
                    word_last = None
                    word_start_time = None

            # ---------- UI drawing ----------
            display_sentence = " ".join(sentence) if sentence else "Listening..."
            if time.time() - last_time > 0.06 or display_sentence != last_display:
                # top bar bg
                (text_w, text_h), baseline = cv2.getTextSize(display_sentence, FONT, 0.8, 2)
                bg_h = text_h + 20
                cv2.rectangle(frame, (0,0), (w, bg_h), BG_COLOR, -1)
                cv2.putText(frame, display_sentence, (10, int(text_h + 8)), FONT, 0.8, SENTENCE_COLOR, 2, cv2.LINE_AA)
                last_display = display_sentence
                last_time = time.time()

            # Show the dominant prediction centered
            if majority:
                disp = majority
                # show hold indicator
                if hold_indicator:
                    disp += " (HOLD)"
                    disp_color = HOLD_COLOR
                else:
                    disp_color = PRED_COLOR

                (pw, ph), pb = cv2.getTextSize(disp, FONT, 1.6, 3)
                px = max(10, (w - pw) // 2)
                py = bg_h + 40 + ph
                cv2.putText(frame, disp, (px, py), FONT, 1.6, disp_color, 3, cv2.LINE_AA)

            # helpful hint text (small)
            cv2.putText(frame, "Signs: HELLO THANK YOU YES NO HELP STOP LOVE HERE OK SMALL END",
                        (10, h-20), FONT, 0.5, (200,200,200), 1, cv2.LINE_AA)

            cv2.imshow("Sign Translator (Real-ish ASL/ISL)", frame)
            if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
