import cv2
from deepface import DeepFace
import time

# ─────────────────────────────────────────
#  Emotion Detection - main.py
#  Uses OpenCV + DeepFace (FER2013 model)
# ─────────────────────────────────────────

# Emoji map for each emotion
EMOTION_EMOJI = {
    "happy":    "😊 Happy",
    "sad":      "😢 Sad",
    "angry":    "😠 Angry",
    "fear":     "😨 Fear",
    "surprise": "😲 Surprise",
    "disgust":  "🤢 Disgust",
    "neutral":  "😐 Neutral",
}

# Color map (BGR) per emotion
EMOTION_COLORS = {
    "happy":    (0, 255, 100),
    "sad":      (255, 100, 0),
    "angry":    (0, 0, 255),
    "fear":     (128, 0, 128),
    "surprise": (0, 200, 255),
    "disgust":  (0, 128, 0),
    "neutral":  (200, 200, 200),
}

def run():
    # Open default camera (change 0 → 1 if laptop camera not detected)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Cannot open camera. Try changing VideoCapture(0) to VideoCapture(1).")
        return

    # Load Haar cascade face detector
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print("✅ Camera started! Press Q to quit.")

    last_emotion = "neutral"
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame from camera.")
            break

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            color = EMOTION_COLORS.get(last_emotion, (200, 200, 200))

            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Analyze every 5 frames for performance
            if frame_count % 5 == 0:
                try:
                    roi = frame[y:y + h, x:x + w]
                    result = DeepFace.analyze(
                        roi,
                        actions=["emotion"],
                        enforce_detection=False,
                        silent=True,
                    )
                    last_emotion = result[0]["dominant_emotion"]

                    # Show top 3 emotion scores
                    scores = result[0]["emotion"]
                    top3 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
                    for i, (emo, score) in enumerate(top3):
                        bar = f"{emo}: {score:.1f}%"
                        cv2.putText(
                            frame, bar,
                            (10, 30 + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            EMOTION_COLORS.get(emo, (255, 255, 255)), 1,
                        )

                except Exception:
                    pass

            # Show dominant emotion label above the rectangle
            label = EMOTION_EMOJI.get(last_emotion, last_emotion.upper())
            cv2.putText(
                frame, label,
                (x, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                EMOTION_COLORS.get(last_emotion, (200, 200, 200)), 2,
            )

        # Instructions overlay
        cv2.putText(
            frame, "Press Q to quit",
            (frame.shape[1] - 180, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1,
        )

        cv2.imshow("Emotion Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("👋 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()