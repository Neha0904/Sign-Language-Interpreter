from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import cv2, mediapipe as mp, pickle, numpy as np, base64, time
from collections import Counter
from flask_sqlalchemy import SQLAlchemy
import os

app = Flask(__name__)
# ================================
# DATABASE CONFIGURATION
# ================================
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:YOUR_PASSWORD@localhost/isl_db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = os.urandom(24)

db = SQLAlchemy(app)
# ================================
# USER MODEL (TABLE)
# ================================
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(100), unique=True, nullable=False)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
# 🔥 CREATE TABLE HERE
with app.app_context():
    db.create_all()

# ================================
# Load models
# ================================
rf_model = pickle.load(open("sign_model.pkl", "rb"))
letter_encoder = pickle.load(open("label_encoder.pkl", "rb"))

# ================================
# Load sentences
# ================================
sentences = []
with open("sentences.txt", "r") as f:
    for line in f:
        clean = line.replace("<START>", "").replace("<END>", "").strip()
        sentences.append(clean)

# ================================
# MediaPipe (Improved)
# ================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ================================
# Variables
# ================================
CHAR_HOLD_TIME = 1.0   # ⏱️ hold letter longer
GAP_TIME = 2.0         # ⛔ strong pause between letters

current_char = ""
prev_char = ""
char_start_time = None
last_added_time = 0

letter_buffer = []

# 🔥 smoothing
prediction_history = []
HISTORY_SIZE = 5

# ================================
# Routes
# ================================
@app.route("/")
#@app.route("/")
def home():
    username = session.get('username')
    return render_template("home.html", username=username)

@app.route("/dictionary")
def dictionary():
    return render_template("dictionary.html")

@app.route("/how")
def how():
    return render_template("how.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/interpreter")
def interpreter():
    if "username" not in session:
        return redirect(url_for("home"))
    return render_template("interpreter.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for('home'))

# ================================
# SIGNUP ROUTE (ADD HERE)
# ================================
@app.route("/signup_submit", methods=["POST"])
def signup_submit():
    email = request.form.get("email")
    username = request.form.get("username")
    password = request.form.get("password")
    confirm_password = request.form.get("confirm_password")

    if password != confirm_password:
        return "Passwords do not match!", 400

    try:
        new_user = User(email=email, username=username, password=password)
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('home'))
    except Exception as e:
        return f"Error: {e}"

# ================================
# LOGIN
# ================================
@app.route("/login_submit", methods=["POST"])
def login_submit():
    username = request.form.get("username")
    password = request.form.get("password")

    user = User.query.filter_by(username=username, password=password).first()

    if user:
        session['user_logged_in'] = True
        session['username'] = user.username
        
        # 🔥 Send response to frontend (instead of redirect)
        return jsonify({"status": "success", "message": "Login Successful!"})
    else:
        return jsonify({"status": "error", "message": "Invalid Credentials"}), 401
# ================================
# Prediction
# ================================
@app.route("/predict", methods=["POST"])
def predict():
    global current_char, prev_char, char_start_time
    global letter_buffer, prediction_history, last_added_time

    print("🔥 API CALLED", flush=True)

    try:
        data = request.json["image"]

        # Decode image
        img_data = base64.b64decode(data.split(',')[1])
        np_arr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"letter": "", "buffer": "", "sentence": ""})

        # Improve input
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 480))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        # ================================
        # ❌ NO HAND → RESET NOISE
        # ================================
        if not results.multi_hand_landmarks:
            prediction_history.clear()
            current_char = ""
            prev_char = ""
            char_start_time = None

            return jsonify({
                "letter": "",
                "buffer": "".join(letter_buffer),
                "sentence": ""
            })

        # ================================
        # Feature extraction
        # ================================
        left_hand = [0]*63
        right_hand = [0]*63

        for idx, hand_lms in enumerate(results.multi_hand_landmarks):
            features = []
            for lm in hand_lms.landmark:
                features.extend([lm.x, lm.y, lm.z])

            label = results.multi_handedness[idx].classification[0].label

            if label == "Left":
                left_hand = features
            else:
                right_hand = features

        input_data = np.array(left_hand + right_hand).reshape(1, -1)

        pred = rf_model.predict(input_data)
        raw_char = letter_encoder.inverse_transform(pred)[0]

        # ================================
        # 🔥 STRONG SMOOTHING (NO NOISE)
        # ================================
        prediction_history.append(raw_char)

        if len(prediction_history) > HISTORY_SIZE:
            prediction_history.pop(0)

        most_common, count = Counter(prediction_history).most_common(1)[0]

        if count >= 4:   # 🔥 strict filter
            current_char = most_common
        else:
            current_char = ""

        print("Detected:", current_char)

        current_time = time.time()

        # ================================
        # 🔥 PAUSE-BASED LETTER ADDING
        # ================================
        if current_char == prev_char and current_char != "":
            if char_start_time is None:
                char_start_time = current_time

            elif current_time - char_start_time >= CHAR_HOLD_TIME:

                # ensure pause before next letter
                if current_time - last_added_time > GAP_TIME:

                    letter_buffer.append(current_char)
                    print("✅ Added:", current_char)

                    last_added_time = current_time

                char_start_time = None
        else:
            char_start_time = None

        prev_char = current_char

        buffer_str = "".join(letter_buffer)

        # ================================
        # 🔥 SENTENCE PREDICTION
        # ================================
        predicted_sentence = ""

        if len(buffer_str) >= 3:
            best_match = ""
            max_score = 0

            for sentence in sentences:
                clean_sentence = sentence.replace(" ", "").lower()

                score = sum(1 for c in buffer_str.lower() if c in clean_sentence)

                if score > max_score:
                    max_score = score
                    best_match = sentence

            if max_score >= 3:
                predicted_sentence = best_match

        return jsonify({
            "letter": current_char,
            "buffer": buffer_str,
            "sentence": predicted_sentence
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({
            "letter": "",
            "buffer": "",
            "sentence": ""
        })

# ================================
# Clear
# ================================
@app.route("/clear", methods=["POST"])
def clear():
    global letter_buffer, prediction_history
    letter_buffer.clear()
    prediction_history.clear()
    return jsonify({"status": "cleared"})

# ================================
# Run
# ================================
if __name__ == "__main__":
    app.run(debug=True)