import cv2
import mediapipe as mp
import pyautogui
import math

print("Starting Hand Mouse Control...")

pyautogui.FAILSAFE = False

# Get screen size
screen_w, screen_h = pyautogui.size()

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera not opening")
    input("Press Enter to exit")
    exit()

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            # Index finger tip
            index_x = int(lm[8].x * w)
            index_y = int(lm[8].y * h)

            # Map to screen
            screen_x = screen_w * lm[8].x
            screen_y = screen_h * lm[8].y

            pyautogui.moveTo(screen_x, screen_y)

            # Thumb tip
            thumb_x = int(lm[4].x * w)
            thumb_y = int(lm[4].y * h)

            # Distance for click
            distance = math.hypot(index_x - thumb_x, index_y - thumb_y)

            # Draw points
            cv2.circle(frame, (index_x, index_y), 10, (0, 255, 0), -1)
            cv2.circle(frame, (thumb_x, thumb_y), 10, (0, 255, 0), -1)

            if distance < 30:
                pyautogui.click()
                cv2.putText(frame, "CLICK", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 0, 255), 2)

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("Hand Mouse Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
