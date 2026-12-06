import math
import time
import cv2
import mediapipe as mp
import pyautogui

# ==============================
# Configuration Parameters
# ==============================
MIN_SCROLL_SPEED = 120
MAX_SCROLL_SPEED = 650
DEFAULT_SCROLL_SPEED = 300
SCROLL_DELAY = 0.25  # Seconds between scroll actions

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# ==============================
# Initialize MediaPipe Hands
# ==============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils


def get_thumb_index_distance(hand_landmarks, frame_width, frame_height):
    """Calculates pixel distance between thumb tip (4) and index finger tip (8)."""
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

    x1, y1 = int(thumb_tip.x * frame_width), int(thumb_tip.y * frame_height)
    x2, y2 = int(index_tip.x * frame_width), int(index_tip.y * frame_height)

    distance = math.hypot(x2 - x1, y2 - y1)
    return distance, (x1, y1), (x2, y2)


def compute_scroll_speed(distance):
    """Maps thumb-to-index pixel distance (roughly 25px to 220px) to scroll speed."""
    min_dist, max_dist = 25.0, 220.0
    clamped = max(min_dist, min(max_dist, distance))
    ratio = (clamped - min_dist) / (max_dist - min_dist)
    return int(MIN_SCROLL_SPEED + ratio * (MAX_SCROLL_SPEED - MIN_SCROLL_SPEED))


def detect_gesture(hand_landmarks, handedness):
    """
    Returns:
      "scroll_up"   -> Open palm (all 5 fingers extended)
      "scroll_down" -> Closed fist (0 fingers extended)
      "none"        -> Any intermediate hand pose
    """
    fingers = []
    finger_tip_ids = [
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP,
    ]

    # Compare fingertip y to PIP joint y (smaller y = higher on screen)
    for tip_id in finger_tip_ids:
        tip = hand_landmarks.landmark[tip_id]
        pip = hand_landmarks.landmark[tip_id - 2]
        fingers.append(1 if tip.y < pip.y else 0)

    # Thumb check accounts for mirrored camera view + handedness
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    if handedness == "Right":
        fingers.append(1 if thumb_tip.x > thumb_ip.x else 0)
    else:
        fingers.append(1 if thumb_tip.x < thumb_ip.x else 0)

    total_up = sum(fingers)
    if total_up == 5:
        return "scroll_up"
    elif total_up == 0:
        return "scroll_down"
    return "none"


def draw_hand_bounding_box(img, hand_landmarks, frame_width, frame_height):
    """Draws a bounding box around all detected hand landmarks."""
    xs = [int(lm.x * frame_width) for lm in hand_landmarks.landmark]
    ys = [int(lm.y * frame_height) for lm in hand_landmarks.landmark]
    pad = 20
    x_min = max(0, min(xs) - pad)
    y_min = max(0, min(ys) - pad)
    x_max = min(frame_width, max(xs) + pad)
    y_max = min(frame_height, max(ys) + pad)
    cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 255), 2)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    prev_time = 0.0
    last_scroll_time = 0.0

    print("Gesture-Controlled Scrolling started. Press 'q' to quit.")
    print("Open palm = Scroll Up | Closed fist = Scroll Down | Thumb-Index gap = Speed")

    while True:
        success, img = cap.read()
        if not success:
            print("Warning: Failed to read frame from webcam.")
            break

        # Mirror view so movements match user perspective
        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        gesture = "none"
        handedness = "None"
        active_speed = DEFAULT_SCROLL_SPEED

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, hand_info in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                handedness = hand_info.classification[0].label

                # Draw skeleton and bounding box
                mp_draw.draw_landmarks(
                    img,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_draw.DrawingSpec(color=(255, 0, 255), thickness=2),
                )
                draw_hand_bounding_box(img, hand_landmarks, w, h)

                # Measure thumb-to-index distance for speed control
                dist, p1, p2 = get_thumb_index_distance(hand_landmarks, w, h)
                active_speed = compute_scroll_speed(dist)
                cv2.line(img, p1, p2, (255, 255, 0), 2)
                cv2.circle(img, p1, 6, (255, 255, 0), -1)
                cv2.circle(img, p2, 6, (255, 255, 0), -1)

                # Detect gesture and trigger scroll with cooldown delay
                gesture = detect_gesture(hand_landmarks, handedness)
                now = time.time()
                if (now - last_scroll_time) >= SCROLL_DELAY:
                    if gesture == "scroll_up":
                        pyautogui.scroll(active_speed)
                        last_scroll_time = now
                    elif gesture == "scroll_down":
                        pyautogui.scroll(-active_speed)
                        last_scroll_time = now

        # Calculate FPS
        curr_time = time.time()
        fps = int(1 / (curr_time - prev_time)) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # Overlay real-time status feedback
        cv2.putText(img, f"Gesture: {gesture}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(img, f"Hand: {handedness}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
        cv2.putText(img, f"Speed: {active_speed}", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.putText(img, f"FPS: {fps}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Gesture-Controlled Scrolling System", img)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()