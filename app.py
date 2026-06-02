from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("iris_model.pkl")

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Flask ML API is running successfully"
    })

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = data.get("features")

    if features is None:
        return jsonify({
            "error": "Please provide features"
        }), 400

    prediction = model.predict([features])

    return jsonify({
        "input": features,
        "prediction": int(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)