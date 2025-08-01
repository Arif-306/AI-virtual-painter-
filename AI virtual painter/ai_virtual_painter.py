"""
AI Virtual Painter

Requirements:
- Python 3
- OpenCV
- MediaPipe
- NumPy

How to install dependencies (if not already installed):
    pip install opencv-python mediapipe numpy

Run this script directly to start the virtual painter.
"""

import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hand model
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Define colors for the toolbar
colors = [(0,0,255), (255,0,0), (0,255,0), (255,0,255)]  # Red, Blue, Green, Purple (BGR)
color_names = ['Red', 'Blue', 'Green', 'Purple']
color = colors[0]  # Default color

# Toolbar settings
toolbar_height = 70

# Canvas for drawing
canvas = None

# Helper function to detect which fingers are up
def fingers_up(hand_landmarks):
    tips = [4, 8, 12, 16, 20]
    fingers = []
    # Thumb
    if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[tips[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)
    # Other fingers
    for id in range(1,5):
        if hand_landmarks.landmark[tips[id]].y < hand_landmarks.landmark[tips[id]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

# Start capturing video
cap = cv2.VideoCapture(0)
prev_x, prev_y = 0, 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Draw toolbar
    for i, c in enumerate(colors):
        x1 = i * w // 4
        x2 = (i+1) * w // 4
        cv2.rectangle(frame, (x1,0), (x2,toolbar_height), c, -1)
        cv2.putText(frame, color_names[i], (x1+20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    
    # Detect hands
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                lm_list.append((int(lm.x * w), int(lm.y * h)))
            fingers = fingers_up(hand_landmarks)
            x1, y1 = lm_list[8]   # Index finger tip
            x2, y2 = lm_list[12]  # Middle finger tip

            # Selection Mode: Both index and middle fingers up
            if fingers[1] and fingers[2]:
                prev_x, prev_y = 0, 0
                # Check if hovering over toolbar
                if y1 < toolbar_height:
                    sel = x1 // (w // 4)
                    color = colors[sel]
                # Draw selection circle
                cv2.circle(frame, (x1, y1), 15, color, cv2.FILLED)
            # Drawing Mode: Only index finger up
            elif fingers[1] and not fingers[2]:
                cv2.circle(frame, (x1, y1), 10, color, cv2.FILLED)
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x1, y1
                cv2.line(canvas, (prev_x, prev_y), (x1, y1), color, 8)
                prev_x, prev_y = x1, y1
            # Clear canvas: All fingers up (open palm)
            elif all(fingers):
                canvas = np.zeros_like(frame)
            else:
                prev_x, prev_y = 0, 0
            # Draw hand landmarks (for visualization)
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Combine canvas and frame
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    # Instructions
    cv2.putText(frame, "Press 'c' to clear, 'q' to quit", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)

    cv2.imshow('AI Virtual Painter', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros_like(frame)

cap.release()
cv2.destroyAllWindows()
