
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load data
print("Loading data...")
df = pd.read_csv('Crop_recommendation.csv')

# Prepare features and target
X = df.drop('label', axis=1)
y = df['label']

# Create mapping for crops to integers as used in app.py
# crop_dict = {1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut", 6: "Papaya", 7: "Orange",
#              8: "Apple", 9: "Muskmelon", 10: "Watermelon", 11: "Grapes", 12: "Mango", 13: "Banana",
#              14: "Pomegranate", 15: "Lentil", 16: "Blackgram", 17: "Mungbean", 18: "Mothbeans",
#              19: "Pigeonpeas", 20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"}
# Note: The original app logic assumes the model returns an integer which maps to a crop name.
# However, sklearn classifiers trained on string labels usually return string labels unless encoded.
# The original code did: `if prediction[0] in crop_dict:`
# This implies the original model was trained on encoded labels (1-22).
# Let's map the labels to numbers to match the app's expectation.

crop_map = {
    "rice": 1, "maize": 2, "jute": 3, "cotton": 4, "coconut": 5, "papaya": 6, "orange": 7,
    "apple": 8, "muskmelon": 9, "watermelon": 10, "grapes": 11, "mango": 12, "banana": 13,
    "pomegranate": 14, "lentil": 15, "blackgram": 16, "mungbean": 17, "mothbeans": 18,
    "pigeonpeas": 19, "kidneybeans": 20, "chickpea": 21, "coffee": 22
}

# Invert map for verification if needed, but we need to map y to integers
y_encoded = y.map(crop_map)

# Check if any labels didn't map (NaN)
if y_encoded.isna().any():
    print("Warning: Some labels in CSV do not match the app's dictionary.")
    print(y[y_encoded.isna()].unique())
    # Fill or drop? For now let's proceed and see.
    
# Split data (optional for full training but good practice)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Pipeline: MinMax -> Standard -> Model
# app.py:
# mx_features = mx.transform(single_pred)
# sc_mx_features = sc.transform(mx_features)
# prediction = model.predict(sc_mx_features)

print("Training Scalers...")
mx = MinMaxScaler()
X_train_mx = mx.fit_transform(X_train)
X_test_mx = mx.transform(X_test)

sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train_mx)
X_test_sc = sc.transform(X_test_mx)

print("Training Model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_sc, y_train)

score = model.score(X_test_sc, y_test)
print(f"Model Accuracy: {score}")

# Save pickle files
print("Saving pickle files...")
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(mx, open('minmaxscaler.pkl', 'wb'))
pickle.dump(sc, open('standscaler.pkl', 'wb'))

print("Done. New pickle files created.")
