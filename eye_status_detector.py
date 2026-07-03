"""
Eye Status Detector
--------------------
Detects whether a person's eyes are open or closed using a webcam,
and prints "Closing" or "Not Closing" accordingly.

Requirements:
    pip install opencv-python mediapipe numpy

Run:
    python eye_status_detector.py

Press 'q' to quit.
"""

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------------
# Settings you can tune
# ---------------------------------------------------------
EAR_THRESHOLD = 0.21   # Lower = eyes must be more closed to trigger "Closing"
                       # Raise this if it's missing real eye closures
                       # Lower this if it triggers too easily

# ---------------------------------------------------------
# MediaPipe Face Mesh setup
# ---------------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Landmark indices for eyes (MediaPipe Face Mesh 468-point model)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye_points, w, h):
    coords = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_points]
    p1, p2, p3, p4, p5, p6 = coords
    vertical1 = euclidean(p2, p6)
    vertical2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)
    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Webcam started. Press 'q' in the video window to quit.")

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to grab frame from webcam.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        status_text = "No Face Detected"
        color = (0, 0, 255)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0

            if avg_ear < EAR_THRESHOLD:
                status_text = "Closing"
                color = (0, 0, 255)  # red
                print("Closing")
            else:
                status_text = "Not Closing"
                color = (0, 255, 0)  # green
                print("Not Closing")

        cv2.putText(
            frame, status_text, (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3
        )

        cv2.imshow("Eye Status Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
