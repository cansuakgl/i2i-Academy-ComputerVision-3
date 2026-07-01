from __future__ import annotations
import math
import urllib.request
from datetime import datetime
from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

WINDOW_NAME = "MediaPipe Hand Detection"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
MODEL_PATH = Path(__file__).resolve().parent.parent / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

TEXT_COLOR = (255, 255, 255)
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 0.9
TEXT_THICKNESS = 2

LANDMARK_COLOR = (255, 255, 0)
CONNECTION_COLOR = (255, 255, 255)
LANDMARK_RADIUS = 5
CONNECTION_THICKNESS = 3

FINGER_TIP_IDS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}

FINGER_PIP_IDS = {
    "thumb": 3,
    "index": 6,
    "middle": 10,
    "ring": 14,
    "pinky": 18,
}

FINGER_MCP_IDS = {
    "thumb": 2,
    "index": 5,
    "middle": 9,
    "ring": 13,
    "pinky": 17,
}

THUMB_OPEN_MARGIN = 1.1

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def ensure_model_downloaded() -> None:
    if MODEL_PATH.exists():
        return
    print(f"Model not found at {MODEL_PATH}. Downloading...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded.")


def distance(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def count_open_fingers(hand_landmarks, handedness_label: str) -> int:
    open_fingers = 0

    thumb_tip = hand_landmarks[FINGER_TIP_IDS["thumb"]]
    thumb_ip = hand_landmarks[FINGER_PIP_IDS["thumb"]]
    thumb_mcp = hand_landmarks[FINGER_MCP_IDS["thumb"]]

    if distance(thumb_tip, thumb_mcp) > distance(thumb_ip, thumb_mcp) * THUMB_OPEN_MARGIN:
        open_fingers += 1

    for finger_name in ("index", "middle", "ring", "pinky"):
        tip = hand_landmarks[FINGER_TIP_IDS[finger_name]]
        pip = hand_landmarks[FINGER_PIP_IDS[finger_name]]
        mcp = hand_landmarks[FINGER_MCP_IDS[finger_name]]

        tip_dist = distance(tip, mcp)
        pip_dist = distance(pip, mcp)

        if tip_dist > pip_dist:
            open_fingers += 1

    return open_fingers


def draw_hand_landmarks(frame, hand_landmarks) -> None:
    height, width = frame.shape[:2]
    points = [
        (int(lm.x * width), int(lm.y * height)) for lm in hand_landmarks
    ]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], CONNECTION_COLOR, CONNECTION_THICKNESS, cv2.LINE_AA)

    for point in points:
        cv2.circle(frame, point, LANDMARK_RADIUS, LANDMARK_COLOR, -1, cv2.LINE_AA)


def draw_text(frame, text: str) -> None:
    (text_width, text_height), baseline = cv2.getTextSize( text, TEXT_FONT, TEXT_SCALE, TEXT_THICKNESS)
    x = frame.shape[1] - text_width - 20
    y = frame.shape[0] - baseline - 20
    cv2.putText(frame, text, (x, y), TEXT_FONT, TEXT_SCALE, TEXT_COLOR, TEXT_THICKNESS, cv2.LINE_AA )


def main() -> None:
    ensure_model_downloaded()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"{timestamp}_cv_detect_hands.mp4"

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Couldn't open webcam")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 20.0

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Couldn't write in the output file")

    base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frame_index = 0

    with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to read a frame from the webcam. Stopping.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(frame_index * (1000.0 / fps))
            frame_index += 1

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            total_open_fingers = 0

            if result.hand_landmarks and result.handedness:
                for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                    draw_hand_landmarks(frame, hand_landmarks)
                    open_fingers = count_open_fingers(hand_landmarks, handedness[0].category_name)
                    total_open_fingers += open_fingers

            draw_text(frame, f"{total_open_fingers}")

            cv2.imshow(WINDOW_NAME, frame)
            writer.write(frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()