# Importing required libraries
import mediapipe as mp
import numpy as np
import cv2

# Initialize webcam capture (0 means default camera)
cap = cv2.VideoCapture(0)

# Take input for dataset name (used to save data later)
name = input("Enter the name of the data : ")

# Initialize MediaPipe holistic model (for face + hands + body)
holistic = mp.solutions.holistic
hands = mp.solutions.hands
holis = holistic.Holistic()  # Load holistic model
drawing = mp.solutions.drawing_utils  # For drawing landmarks on image

# X will store all landmark data, data_size tracks number of samples collected
X = []
data_size = 0

# Start infinite loop for continuous video capture
while True:
    lst = []  # Temporary list to store one frame’s landmark data

    # Read frame from webcam
    _, frm = cap.read()

    # Flip the frame horizontally for mirror effect
    frm = cv2.flip(frm, 1)

    # Convert frame color to RGB (MediaPipe requires RGB input)
    res = holis.process(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))

    # If face landmarks are detected
    if res.face_landmarks:
        # Normalize all face landmark positions with respect to landmark[1]
        # 468 landmarks on the face
        for i in res.face_landmarks.landmark:
            lst.append(i.x - res.face_landmarks.landmark[1].x)
            lst.append(i.y - res.face_landmarks.landmark[1].y)

        # If left hand landmarks detected, normalize with respect to landmark[8] (index fingertip)
        # 21 landmarks on the left hand
        if res.left_hand_landmarks:
            for i in res.left_hand_landmarks.landmark:
                lst.append(i.x - res.left_hand_landmarks.landmark[8].x)
                lst.append(i.y - res.left_hand_landmarks.landmark[8].y)
        else:
            # If no left hand detected, append 0s (42 values = 21 landmarks * 2 coordinates)
            for i in range(42):
                lst.append(0.0)

        # If right hand landmarks detected, normalize with respect to landmark[8] (index fingertip)
        # 21 landmarks on the right hand
        if res.right_hand_landmarks:
            for i in res.right_hand_landmarks.landmark:
                lst.append(i.x - res.right_hand_landmarks.landmark[8].x)
                lst.append(i.y - res.right_hand_landmarks.landmark[8].y)
        else:
            # If no right hand detected, append 0s
            for i in range(42):
                lst.append(0.0)

        # Append the collected frame data to X
        X.append(lst)
        data_size = data_size+1  # Increment sample count

    # Draw detected landmarks on frame
    drawing.draw_landmarks(frm, res.face_landmarks, holistic.FACEMESH_CONTOURS)
    drawing.draw_landmarks(frm, res.left_hand_landmarks, hands.HAND_CONNECTIONS)
    drawing.draw_landmarks(frm, res.right_hand_landmarks, hands.HAND_CONNECTIONS)

    # Display number of frames (samples) collected so far
    cv2.putText(frm, str(data_size), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show the live video feed
    cv2.imshow("window", frm)

    # Stop capturing if 'Esc' is pressed or 100 samples are collected
    if cv2.waitKey(1) == 27 or data_size > 99:
        cv2.destroyAllWindows()
        cap.release()
        break

# Save collected landmark data as NumPy array file
np.save(f"{name}.npy", np.array(X))

# Print the shape of saved data for confirmation
print(np.array(X).shape)
