# -------------------------------
# 🎵 Emotion-Based Music Recommendation System
# -------------------------------
# This program detects the user's facial and hand landmarks in real-time using Mediapipe,
# predicts their emotion using a trained neural network model,
# and opens a matching Spotify playlist based on the detected emotion.

import cv2
import numpy as np
import mediapipe as mp
from keras.models import load_model
import webbrowser
import random  # For selecting random playlists


# The model is pre-trained on emotion data and saved as model.h5
# Labels.npy contains the emotion names corresponding to model outputs.

model = load_model("model.h5")
labels = np.load("labels.npy")

# 🎧 Emotion-to-Music Mapping
# Each emotion corresponds to multiple Spotify playlists.
# A random playlist will be chosen for each detected emotion.
emotion_music = {
    'happy': [
        'https://open.spotify.com/playlist/37i9dQZF1DXdPec7aLTmlC',
        'https://open.spotify.com/playlist/37i9dQZF1DX3rxVfibe1L0',
        'https://open.spotify.com/playlist/37i9dQZF1DWYBO1MoTDhZI'
    ],
    'sad': [
        'https://open.spotify.com/playlist/37i9dQZF1DWVrtsSlLKzro',
        'https://open.spotify.com/playlist/37i9dQZF1DWX83CujKHHOn',
        'https://open.spotify.com/playlist/37i9dQZF1DX7qK8ma5wgG1'
    ],
    'angry': [
        'https://open.spotify.com/playlist/37i9dQZF1DWX83CujKHHOn',
        'https://open.spotify.com/playlist/37i9dQZF1DWYBO1MoTDhZI',
        'https://open.spotify.com/playlist/37i9dQZF1DX9qNs32fujYe'
    ],
    'neutral': [
        'https://open.spotify.com/playlist/37i9dQZF1DX3rxVfibe1L0',
        'https://open.spotify.com/playlist/37i9dQZF1DX0XUsuxWHRQd',
        'https://open.spotify.com/playlist/37i9dQZF1DWYmmr74INQlb'
    ]
}


# Mediapipe Holistic detects face and hand landmarks.
# Drawing utils are used to visualize these landmarks.
holistic = mp.solutions.holistic
hands = mp.solutions.hands
holis = holistic.Holistic()
drawing = mp.solutions.drawing_utils

# -------------------------------
# 📷 Start Webcam Capture
# -------------------------------
cap = cv2.VideoCapture(0)
print("Starting webcam... Press ESC to quit.")

# Flags and counters
opened_once = False   # Ensures Spotify opens only once
frame_count = 0       # Tracks frames to ensure stability

# 🔁 Real-Time Emotion Detection Loop

while True:
    lst = []
    ret, frame = cap.read()
    if not ret:
        break  # Exit if camera fails

    # Flip frame horizontally for mirror view
    frame = cv2.flip(frame, 1)
    frame_count += 1

    # Convert image to RGB (Mediapipe requires RGB format)
    res = holis.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


    # 🧠 Extract Landmarks (Face + Hands)

    if res.face_landmarks:
        # Normalize face landmarks relative to the first face point
        for i in res.face_landmarks.landmark:
            lst.append(i.x - res.face_landmarks.landmark[1].x)
            lst.append(i.y - res.face_landmarks.landmark[1].y)

        # Left hand landmarks
        if res.left_hand_landmarks:
            for i in res.left_hand_landmarks.landmark:
                lst.append(i.x - res.left_hand_landmarks.landmark[8].x)
                lst.append(i.y - res.left_hand_landmarks.landmark[8].y)
        else:
            lst.extend([0.0] * 42)  # Pad if left hand not detected

        # Right hand landmarks
        if res.right_hand_landmarks:
            for i in res.right_hand_landmarks.landmark:
                lst.append(i.x - res.right_hand_landmarks.landmark[8].x)
                lst.append(i.y - res.right_hand_landmarks.landmark[8].y)
        else:
            lst.extend([0.0] * 42)  # Pad if right hand not detected


        # 🤖 Predict Emotion from Landmarks
        lst = np.array(lst).reshape(1, -1)
        pred = labels[np.argmax(model.predict(lst))]
        pred_lower = pred.lower()

        # Display detected emotion on frame
        cv2.putText(frame, f'Emotion: {pred}', (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # 🎵 Open Spotify Playlist (Only Once After 10 Frames)
        if frame_count >= 50 and not opened_once and pred_lower in emotion_music:
            playlist = random.choice(emotion_music[pred_lower])  # Pick random playlist
            print(f"\n🎵 Detected Emotion: {pred}")
            print(f"Opening random playlist: {playlist}")
            webbrowser.open(playlist)
            opened_once = True  # Prevents reopening new tabs

    # 🖌️ Draw Landmarks on Frame
    drawing.draw_landmarks(frame, res.face_landmarks, holistic.FACEMESH_CONTOURS)
    drawing.draw_landmarks(frame, res.left_hand_landmarks, hands.HAND_CONNECTIONS)
    drawing.draw_landmarks(frame, res.right_hand_landmarks, hands.HAND_CONNECTIONS)

    # Display the webcam window
    cv2.imshow("Emotion Music Recommender", frame)

    # Exit on 'ESC' key
    if cv2.waitKey(1) == 27:
        break
        
cap.release()
cv2.destroyAllWindows()
