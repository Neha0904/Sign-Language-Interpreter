import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Read CSV safely
data = pd.read_csv("hand_landmarks.csv", header=None, low_memory=False)

# Features and labels
X = data.iloc[:, :-1]
y = data.iloc[:, -1].astype(str)   # 🔥 IMPORTANT FIX

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Save model and encoder
with open("sign_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

print("✅ Two-hand model trained successfully")
