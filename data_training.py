# -------------------------------------------------------------
# 📦 Import Required Libraries
# -------------------------------------------------------------
import os                     # For file handling and directory operations
import numpy as np            # For numerical operations and array handling
import cv2                    # For potential image processing (though unused here)
from tensorflow.keras.utils import to_categorical  # For one-hot encoding of labels
from keras.layers import Input, Dense              # For defining neural network layers
from keras.models import Model                     # For creating and training the model

# -------------------------------------------------------------
# ⚙️ Initialize Variables
# -------------------------------------------------------------
is_init = False   # To check if the first .npy file has been loaded
size = -1         # Will hold the number of samples in the first .npy file

label = []        # List to store label names (emotion categories)
dictionary = {}   # To map each label name to a numerical value
c = 0             # Counter for assigning label indices

# -------------------------------------------------------------
# 📂 Load All .npy Data Files (Except 'labels.npy')
# -------------------------------------------------------------
for i in os.listdir():  
	if i.split(".")[-1] == "npy" and not(i.split(".")[0] == "labels"):  
		# Load the first .npy file to initialize arrays
		if not(is_init):
			is_init = True 
			X = np.load(i)  # Load feature data
			size = X.shape[0]
			# Create initial label array for this file
			y = np.array([i.split('.')[0]] * size).reshape(-1, 1)
		else:
			# Concatenate subsequent .npy files with the existing data
			X = np.concatenate((X, np.load(i)))
			y = np.concatenate((y, np.array([i.split('.')[0]] * size).reshape(-1, 1)))

		# Store the label name and assign an index in dictionary
		label.append(i.split('.')[0])
		dictionary[i.split('.')[0]] = c  
		c = c + 1

# -------------------------------------------------------------
# 🔢 Convert Label Names to Numerical Values
# -------------------------------------------------------------
for i in range(y.shape[0]):
	y[i, 0] = dictionary[y[i, 0]]
y = np.array(y, dtype="int32")  # Convert to integer type

# -------------------------------------------------------------
# 🎯 One-Hot Encode the Labels
# Example: label 0 -> [1,0], label 1 -> [0,1]
# -------------------------------------------------------------
y = to_categorical(y)

# -------------------------------------------------------------
# 🔀 Shuffle Data for Randomized Training
# -------------------------------------------------------------
X_new = X.copy()
y_new = y.copy()
counter = 0 

cnt = np.arange(X.shape[0])   # Generate an array of indices
np.random.shuffle(cnt)        # Shuffle the indices randomly

# Apply the shuffled indices to X and y
for i in cnt: 
	X_new[counter] = X[i]
	y_new[counter] = y[i]
	counter = counter + 1

# -------------------------------------------------------------
# 🧠 Define the Neural Network Architecture
# -------------------------------------------------------------
ip = Input(shape=(X.shape[1]))                # Input layer (feature vector)
m = Dense(512, activation="relu")(ip)         # Hidden layer with 512 neurons
m = Dense(256, activation="relu")(m)          # Hidden layer with 256 neurons
op = Dense(y.shape[1], activation="softmax")(m)  # Output layer with softmax activation

model = Model(inputs=ip, outputs=op)          # Create the model

# -------------------------------------------------------------
# ⚡ Compile the Model
# -------------------------------------------------------------
model.compile(
	optimizer='rmsprop',                      # RMSProp optimizer
	loss="categorical_crossentropy",          # Multi-class classification loss
	metrics=['acc']                           # Track accuracy
)

# -------------------------------------------------------------
# 🏋️ Train the Model
# -------------------------------------------------------------
model.fit(X, y, epochs=50)                    # Train for 50 epochs

# -------------------------------------------------------------
# 💾 Save Model and Labels
# -------------------------------------------------------------
model.save("model.h5")                        # Save trained model
np.save("labels.npy", np.array(label))        # Save label names
