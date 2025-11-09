# Import necessary libraries
import cv2                    # For camera input and image processing
import numpy as np            # For numerical operations
import mediapipe as mp        # For landmark (face and hand) detection
from keras.models import load_model  # For loading the pre-trained emotion detection model

# Load the pre-trained emotion recognition model
model = load_model("model.h5")

# Load label names (emotions) corresponding to model predictions
label = np.load("labels.npy")

# Initialize Mediapipe holistic model to detect face and hands
holistic = mp.solutions.holistic
hands = mp.solutions.hands
holis = holistic.Holistic()

# Drawing utility to visualize landmarks
drawing = mp.solutions.drawing_utils

# Initialize webcam (0 = default webcam)
cap = cv2.VideoCapture(0)

# Continuous loop to process frames from the webcam
while True:
    lst = []  # List to store landmark coordinates

    # Capture frame from webcam
    _, frm = cap.read()

    # Flip frame horizontally for a mirror-like view
    frm = cv2.flip(frm, 1)

    # Process the frame using Mediapipe holistic to detect landmarks
    res = holis.process(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))

    # Check if face landmarks are detected
    if res.face_landmarks:
        # Extract relative face landmark coordinates
        for i in res.face_landmarks.landmark:
            lst.append(i.x - res.face_landmarks.landmark[1].x)
            lst.append(i.y - res.face_landmarks.landmark[1].y)

        # Check if left hand landmarks are detected
        if res.left_hand_landmarks:
            for i in res.left_hand_landmarks.landmark:
                lst.append(i.x - res.left_hand_landmarks.landmark[8].x)
                lst.append(i.y - res.left_hand_landmarks.landmark[8].y)
        else:
            # Append zeros if left hand not detected
            for i in range(42):
                lst.append(0.0)

        # Check if right hand landmarks are detected
        if res.right_hand_landmarks:
            for i in res.right_hand_landmarks.landmark:
                lst.append(i.x - res.right_hand_landmarks.landmark[8].x)
                lst.append(i.y - res.right_hand_landmarks.landmark[8].y)
        else:
            # Append zeros if right hand not detected
            for i in range(42):
                lst.append(0.0)

        # Convert list to numpy array and reshape for model prediction
        lst = np.array(lst).reshape(1, -1)

        # Predict emotion using the trained model
        pred = label[np.argmax(model.predict(lst))]

        # Print and display predicted emotion on screen
        print(pred)
        cv2.putText(frm, pred, (50, 50), cv2.FONT_ITALIC, 1, (255, 0, 0), 2)

    # Draw detected landmarks on the frame
    drawing.draw_landmarks(frm, res.face_landmarks, holistic.FACEMESH_CONTOURS)
    drawing.draw_landmarks(frm, res.left_hand_landmarks, hands.HAND_CONNECTIONS)
    drawing.draw_landmarks(frm, res.right_hand_landmarks, hands.HAND_CONNECTIONS)

    # Display the processed video frame
    cv2.imshow("window", frm)

    # Exit the loop when 'Esc' key (ASCII 27) is pressed
    if cv2.waitKey(1) == 27:
        cv2.destroyAllWindows()
        cap.release()
        break
