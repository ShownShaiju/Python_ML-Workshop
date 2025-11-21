import cv2
from deepface import DeepFace
import pyttsx3
import threading
import time

# TTS setup
engine = pyttsx3.init()
lock = threading.Lock()

def speak_async(text):
    def runner():
        with lock:
            engine.say(text)
            engine.runAndWait()
    threading.Thread(target=runner, daemon=True).start()

# Webcam
cap = cv2.VideoCapture(0)

last_emotion = None
last_analysis = 0
ANALYSIS_INTERVAL = 0.5  # analyze every 0.5 second

results = [{"dominant_emotion": "None"}]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()

    # Run DeepFace only every X seconds
    if now - last_analysis > ANALYSIS_INTERVAL:
        try:
            results = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        except:
            results = [{"dominant_emotion": "None"}]
        last_analysis = now

    # Show emotion
    emotion = results[0]['dominant_emotion']
    cv2.putText(frame, f'Emotion: {emotion}', (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Speak only when emotion changes
    if emotion != last_emotion and emotion != "None":
        speak_async(emotion)
        last_emotion = emotion

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()