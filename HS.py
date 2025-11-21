import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque, Counter

# ================================================================
# CONFIG
# ================================================================
DETECTION_CONF = 0.7
TRACKING_CONF = 0.5
BUFFER_LEN = 7
WORD_HOLD_TIME = 0.7  # seconds to register a gesture as a word

# ================================================================
# INIT MEDIAPIPE
# ================================================================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=DETECTION_CONF,
    min_tracking_confidence=TRACKING_CONF
)

# ================================================================
# HELPERS
# ================================================================
def landmark_np(lm, w, h):
    return np.array([lm.x * w, lm.y * h, lm.z * max(w, h)], dtype=np.float32)

def fingers_status(hand_lm, img_w, img_h):
    lm = [landmark_np(l, img_w, img_h) for l in hand_lm.landmark]
    status = {}
    tips = {"thumb":4, "index":8, "middle":12, "ring":16, "pinky":20}
    pip  = {"thumb":2, "index":6, "middle":10, "ring":14, "pinky":18}

    for f in ["index","middle","ring","pinky"]:
        status[f] = lm[tips[f]][1] < lm[pip[f]][1]

    thumb_tip_x = lm[4][0]
    thumb_ip_x = lm[2][0]
    thumb_mcp_x = lm[1][0]
    status["thumb"] = abs(thumb_tip_x - thumb_mcp_x) > abs(thumb_ip_x - thumb_mcp_x) + 10

    status["lm"] = lm
    return status

def distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def predict_gesture(s):
    thumb = s["thumb"]
    idx = s["index"]
    mid = s["middle"]
    ring = s["ring"]
    pink = s["pinky"]
    lm = s["lm"]

    # STOP / NO
    if not thumb and not idx and not mid and not ring and not pink:
        return "NO"

    # OPEN PALM
    if thumb and idx and mid and ring and pink:
        return "HELLO"

    # THUMB UP
    if thumb and not idx and not mid and not ring and not pink:
        return "YES"

    # V-SIGN
    if idx and mid and not ring and not pink:
        return "END"

    # INDEX POINT
    if idx and not mid and not ring and not pink:
        return "POINT"

    # OK SIGN (thumb touching index)
    if distance(lm[4][:2], lm[8][:2]) < 40 and idx and thumb:
        return "OK"

    return None

# ================================================================
# SENTENCE VARIABLES
# ================================================================
sentence = []
word_last = None
word_start_time = None

pred_buffer = deque(maxlen=BUFFER_LEN)
last_display = ""
last_time = time.time()

# ================================================================
# CAMERA
# ================================================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Webcam not found.")

font = cv2.FONT_HERSHEY_SIMPLEX

# ================================================================
# MAIN LOOP
# ================================================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    current_pred = None

    if results.multi_hand_landmarks:
        hand_lm = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

        s = fingers_status(hand_lm, w, h)
        current_pred = predict_gesture(s)

        if current_pred:
            cx, cy = int(s["lm"][0][0]), int(s["lm"][0][1])
            cv2.putText(frame, current_pred, (cx, max(30, cy - 20)),
                        font, 0.7, (255, 255, 255), 2)

    # Smoothing (majority vote)
    pred_buffer.append(current_pred)
    votes = [p for p in pred_buffer if p]
    majority = Counter(votes).most_common(1)[0][0] if votes else None

    # ================================================================
    # SENTENCE LOGIC
    # ================================================================
    # Gesture → Word mapping
    mapping = {
        "HELLO": "HELLO",
        "YES": "YES",
        "NO": "NO",
        "POINT": "HERE",
        "OK": "OK",
        "END": "END"
    }

    current_word = mapping.get(majority, None)

    # Word hold logic
    if current_word == word_last:
        if word_start_time and (time.time() - word_start_time >= WORD_HOLD_TIME):
            if current_word not in ["END", None]:
                sentence.append(current_word)

                # auto grammar rules
                if current_word == "HELLO":
                    pass
                if current_word == "HERE":
                    sentence.append("IS")
                if current_word == "YES":
                    pass
                if current_word == "NO":
                    pass

            # end gesture = finalize
            if current_word == "END":
                if len(sentence) > 0:
                    final = " ".join(sentence)
                    print("\nFINAL SENTENCE:", final)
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

    # ================================================================
    # UI DISPLAY (smooth)
    # ================================================================
    display_sentence = " ".join(sentence) if sentence else "Listening..."

    if time.time() - last_time > 0.08 or display_sentence != last_display:
        cv2.rectangle(frame, (0,0), (w,40), (0,0,0), -1)
        cv2.putText(frame, display_sentence, (10,28),
                    font, 0.8, (0,255,150), 2)
        last_display = display_sentence
        last_time = time.time()

    cv2.imshow("Sign to Sentence Translator", frame)
    if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()
