# sign_translate_demo.py
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque, Counter
import smtplib
from email.message import EmailMessage

# ---------- CONFIG ----------
DETECTION_CONF = 0.7
TRACKING_CONF = 0.5

# smoothing buffer size for majority voting
BUFFER_LEN = 7

# HELP detection: both palms open for this many seconds triggers SMTP alert
HELP_HOLD_SECONDS = 1.5

# SMTP config: fill if you want email alerts when HELP is detected
SMTP_ENABLED = False
SMTP_SERVER = "smtp.example.com"
SMTP_PORT = 587
SMTP_USER = "you@example.com"
SMTP_PASS = "password"
ALERT_TO = "recipient@example.com"
# ----------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=DETECTION_CONF,
    min_tracking_confidence=TRACKING_CONF
)

# helpers
def landmark_to_np(lm, w, h):
    return np.array([lm.x * w, lm.y * h, lm.z * max(w, h)], dtype=np.float32)

def fingers_status(hand_landmarks, img_w, img_h):
    """
    Return a dict with finger up/down booleans for one hand.
    Uses tips vs pip positions for fingers. Thumb uses x-axis comparison.
    """
    lm = [landmark_to_np(l, img_w, img_h) for l in hand_landmarks.landmark]
    status = {}
    # finger indexes in mediapipe
    tips_ids = {"thumb":4, "index":8, "middle":12, "ring":16, "pinky":20}
    pip_ids = {"thumb":2, "index":6, "middle":10, "ring":14, "pinky":18}
    # For index/middle/ring/pinky: if tip y < pip y => finger up (y grows downward)
    for finger in ["index","middle","ring","pinky"]:
        status[finger] = lm[tips_ids[finger]][1] < lm[pip_ids[finger]][1]
    # Thumb: compare tip x and ip x relative to hand orientation
    # Simple heuristic: if tip x < ip x -> thumb left; if > -> thumb right
    # We'll decide "up" if thumb is away from palm (compared to MCP)
    thumb_tip_x = lm[tips_ids["thumb"]][0]
    thumb_ip_x  = lm[pip_ids["thumb"]][0]
    thumb_mcp_x = lm[1][0]  # wrist neighbor
    # If thumb_tip is further from wrist than thumb_ip along x, it's extended
    status["thumb"] = abs(thumb_tip_x - thumb_mcp_x) > abs(thumb_ip_x - thumb_mcp_x) + 10
    # palm center y for orientation
    status["palm_y"] = np.mean([lm[i][1] for i in [0,1,5,9,13,17]])
    # wrist x center
    status["wrist_x"] = lm[0][0]
    # key landmarks for extra tests
    status["lm"] = lm
    return status

def distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def predict_gesture(hand_status):
    """
    Heuristic rules to map finger configuration -> gesture text.
    Returns None if unknown.
    """
    s = hand_status
    thumb = s["thumb"]
    idx = s["index"]
    mid = s["middle"]
    ring = s["ring"]
    pink = s["pinky"]
    lm = s["lm"]

    # FIST: all fingers down
    if not thumb and not idx and not mid and not ring and not pink:
        return "NO/STOP"

    # OPEN PALM: all fingers up
    if thumb and idx and mid and ring and pink:
        return "HELLO"

    # THUMB UP: thumb extended, other fingers down
    if thumb and not idx and not mid and not ring and not pink:
        # ensure thumb is up relative to wrist y (rough)
        # check vertical position of thumb tip vs wrist
        if lm[4][1] < lm[0][1] - 10:
            return "YES (thumbs up)"
        else:
            # could be thumb to side, still treat as YES
            return "YES (thumb)"

    # VICTORY: index+middle up, others down
    if idx and mid and not ring and not pink:
        return "THANKS/VICTORY"

    # POINT: index up, others down
    if idx and not mid and not ring and not pink:
        # if index tip far from index mcp along y, treat as pointing
        return "HERE / POINT"

    # OK: thumb and index touching (distance small)
    tip_thumb = lm[4][:2]
    tip_index = lm[8][:2]
    if distance(tip_thumb, tip_index) < 40 and idx and thumb:
        return "OK"

    return None

# smoothing / debounce buffer
pred_buffer = deque(maxlen=BUFFER_LEN)
last_display = ""
last_time = time.time()

# HELP detection
help_start = None
help_triggered = False

def send_help_email():
    if not SMTP_ENABLED:
        print("[SMTP] SMTP not enabled, skipping email.")
        return
    try:
        msg = EmailMessage()
        msg["Subject"] = "HELP alert from Sign Translator Demo"
        msg["From"] = SMTP_USER
        msg["To"] = ALERT_TO
        msg.set_content("A HELP gesture was detected by the Sign Translator demo at {}\n".format(time.ctime()))
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as s:
            s.starttls()
            s.login(SMTP_USER, SMTP_PASS)
            s.send_message(msg)
        print("[SMTP] Alert email sent.")
    except Exception as e:
        print("[SMTP] Failed to send email:", e)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Webcam not found. Quit.")

font = cv2.FONT_HERSHEY_SIMPLEX

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        current_pred = None
        both_palms_open = False

        if results.multi_hand_landmarks:
            # process each hand
            hands_statuses = []
            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                s = fingers_status(hand_landmarks, w, h)
                hands_statuses.append(s)
                # draw landmarks
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                g = predict_gesture(s)
                if g:
                    current_pred = g
                # small text near the hand
                cx = int(s["lm"][0][0])
                cy = int(s["lm"][0][1]) - 30
                if g:
                    cv2.putText(frame, g, (cx, max(20, cy)), font, 0.6, (255,255,255), 2, cv2.LINE_AA)

            # HELP detection: both hands present and both palms open
            if len(hands_statuses) >= 2:
                palms = [all([hs["index"], hs["middle"], hs["ring"], hs["pinky"], hs["thumb"]]) for hs in hands_statuses]
                if all(palms):
                    both_palms_open = True
                else:
                    both_palms_open = False
            else:
                both_palms_open = False
        else:
            current_pred = None
            both_palms_open = False

        # HELP logic: if both_palms_open sustained for HELP_HOLD_SECONDS, trigger
        now = time.time()
        if both_palms_open:
            if help_start is None:
                help_start = now
                help_triggered = False
            else:
                elapsed = now - help_start
                if (elapsed >= HELP_HOLD_SECONDS) and (not help_triggered):
                    help_triggered = True
                    # show big alert and optionally send SMTP
                    print("[ALERT] HELP gesture detected for {:.2f}s".format(elapsed))
                    send_help_email()
        else:
            help_start = None
            help_triggered = False

        # smoothing majority vote
        pred_buffer.append(current_pred)
        # majority of non-None values
        votes = [p for p in pred_buffer if p]
        majority = None
        if votes:
            majority = Counter(votes).most_common(1)[0][0]

        # display majority or HELP alert
        if help_triggered:
            display_text = "HELP!"
            color = (0,0,255)
        elif majority:
            display_text = majority
            color = (50,205,50)
        else:
            display_text = "Listening..."
            color = (200,200,200)

        # Only update overlay every 0.1s to avoid flicker
        if time.time() - last_time > 0.08 or display_text != last_display:
            # big top text
            cv2.rectangle(frame, (0,0), (w,40), (0,0,0), -1)
            cv2.putText(frame, display_text, (10,30), font, 0.9, color, 2, cv2.LINE_AA)
            last_display = display_text
            last_time = time.time()

        cv2.imshow("Sign Translator Demo", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
