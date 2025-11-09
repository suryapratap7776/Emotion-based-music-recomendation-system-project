# -------------------------------
# 📦 Import Required Libraries
# -------------------------------
import streamlit as st                           # For creating the web-based user interface
from streamlit_webrtc import webrtc_streamer      # For accessing webcam and real-time video streaming in Streamlit
import av                                        # For handling video frame data
import cv2                                       # For computer vision operations (OpenCV)
import numpy as np                               # For numerical operations
import mediapipe as mp                           # For facial and hand landmark detection
from keras.models import load_model              # For loading the trained emotion classification model
import webbrowser                                # For opening YouTube links in the browser

# -------------------------------
# 🎯 Load Pre-trained Model & Labels
# -------------------------------
model = load_model("model.h5")                   # Load the trained emotion detection model
label = np.load("labels.npy")                    # Load the emotion labels (e.g., happy, sad, angry, etc.)

# -------------------------------
# 🧠 Initialize Mediapipe Models
# -------------------------------
holistic = mp.solutions.holistic                 # Access Mediapipe's holistic model (face + hands)
hands = mp.solutions.hands                       # Access Mediapipe's hand model
holis = holistic.Holistic()                      # Initialize holistic model instance
drawing = mp.solutions.drawing_utils             # Utility for drawing detected landmarks

# -------------------------------
# 🌐 Streamlit App Title
# -------------------------------
st.header("🎵 Emotion Based Music Recommender")  # Display the app header/title

# -------------------------------
# ⚙️ Initialize Session State
# -------------------------------
# 'run' is used to track whether the camera should run or not
if "run" not in st.session_state:
    st.session_state["run"] = True

# -------------------------------
# 📂 Load Previously Detected Emotion
# -------------------------------
# Try loading the last saved emotion; if not found, use an empty string
try:
    emotion = np.load("emotion.npy")[0]
except:
    emotion = ""

# -------------------------------
# 🎥 EmotionProcessor Class
# -------------------------------
# Handles frame-by-frame webcam processing for emotion detection
class EmotionProcessor:
    def recv(self, frame):
        # Convert the incoming video frame to a NumPy array
        frm = frame.to_ndarray(format="bgr24")

        # Flip horizontally for a mirror-like view
        frm = cv2.flip(frm, 1)

        # Convert BGR to RGB (Mediapipe expects RGB)
        res = holis.process(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))

        lst = []  # List to hold facial and hand landmark coordinates

        # If face landmarks are detected
        if res.face_landmarks:
            # Extract relative coordinates for all facial landmarks
            for i in res.face_landmarks.landmark:
                lst.append(i.x - res.face_landmarks.landmark[1].x)
                lst.append(i.y - res.face_landmarks.landmark[1].y)

            # Extract left hand landmarks (if visible)
            if res.left_hand_landmarks:
                for i in res.left_hand_landmarks.landmark:
                    lst.append(i.x - res.left_hand_landmarks.landmark[8].x)
                    lst.append(i.y - res.left_hand_landmarks.landmark[8].y)
            else:
                # Append zeros if left hand is not detected (maintains consistent feature size)
                for _ in range(42):
                    lst.append(0.0)

            # Extract right hand landmarks (if visible)
            if res.right_hand_landmarks:
                for i in res.right_hand_landmarks.landmark:
                    lst.append(i.x - res.right_hand_landmarks.landmark[8].x)
                    lst.append(i.y - res.right_hand_landmarks.landmark[8].y)
            else:
                # Append zeros if right hand is not detected
                for _ in range(42):
                    lst.append(0.0)

            # Convert list to a NumPy array and reshape for model prediction
            lst = np.array(lst).reshape(1, -1)

            # Predict emotion using the trained model
            pred = label[np.argmax(model.predict(lst))]

            # Display detected emotion on the video frame
            cv2.putText(frm, pred, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            # Save the detected emotion to a file (for later retrieval)
            np.save("emotion.npy", np.array([pred]))

        # Draw detected landmarks (face and both hands) on the video feed
        drawing.draw_landmarks(frm, res.face_landmarks, holistic.FACEMESH_TESSELATION)
        drawing.draw_landmarks(frm, res.left_hand_landmarks, hands.HAND_CONNECTIONS)
        drawing.draw_landmarks(frm, res.right_hand_landmarks, hands.HAND_CONNECTIONS)

        # Return the processed frame back to the webcam stream
        return av.VideoFrame.from_ndarray(frm, format="bgr24")

# -------------------------------
# 🌍 Language Input
# -------------------------------
# User inputs their preferred language for song recommendations
lang = st.text_input("Enter your preferred language for songs (e.g., Hindi, English, Spanish)")

# -------------------------------
# 📸 Start Webcam Stream
# -------------------------------
# Start webcam stream once a language is entered
if lang:
    webrtc_streamer(
        key="emotion_detector",                  # Unique stream key
        video_processor_factory=EmotionProcessor, # Use the EmotionProcessor for frame processing
        media_stream_constraints={"video": True, "audio": False},  # Enable video only
    )

# -------------------------------
# 🎵 Song Recommendation Button
# -------------------------------
# Button to get song recommendations based on detected emotion
btn = st.button("Recommend me songs")

# -------------------------------
# 🎧 Action on Button Click
# -------------------------------
if btn:
    # Try loading the most recently saved emotion
    try:
        emotion = np.load("emotion.npy")[0]
    except:
        emotion = ""

    # If no emotion has been captured yet
    if not emotion:
        st.warning("⚠️ Please let me capture your emotion first!")  # Warn user to enable webcam first
    else:
        # Display detected emotion and open YouTube for recommended songs
        st.success(f"Detected Emotion: {emotion}")
        webbrowser.open(f"https://www.youtube.com/results?search_query={lang}+{emotion}+song")

        # Reset emotion file after recommendation
        np.save("emotion.npy", np.array([""]))
