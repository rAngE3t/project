from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)   # ✅ MUST come before routes

model = joblib.load("model/demo_model_knn.pkl")  # optional optimization

@app.route('/')
def home():
    return render_template("home.html")


@app.route("/prediction", methods=['GET', 'POST'])
def prediction():
    if request.method == 'POST':
        sl = request.form.get("sepalL")
        sb = request.form.get("sepalB")
        pl = request.form.get("petalL")
        pb = request.form.get("petalB")

        if not all([sl, sb, pl, pb]):
            return "Please fill all fields"

        try:
            sl, sb, pl, pb = float(sl), float(sb), float(pl), float(pb)
        except ValueError:
            return "Enter valid numbers"

        data_point = np.array([[sl, sb, pl, pb]])
        result = model.predict(data_point)

        return str(result)

    return "Invalid request"


if __name__ == "__main__":
    app.run(debug=True)