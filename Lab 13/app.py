
from flask import Flask, request, render_template_string
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained Titanic model
model = joblib.load("titanic_best_model.pkl")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Titanic Survival Predictor</title>
    <style>
        body {
            font-family: Arial;
            background: #eef2f7;
            padding: 30px;
        }
        .container {
            max-width: 500px;
            margin: auto;
            background: white;
            padding: 25px;
            border-radius: 12px;
        }
        input, select, button {
            width: 100%;
            padding: 11px;
            margin: 8px 0 15px;
            box-sizing: border-box;
        }
        button {
            background: #1769aa;
            color: white;
            border: none;
            cursor: pointer;
        }
        .result { color: green; }
        .error { color: red; }
    </style>
</head>
<body>
<div class="container">
    <h2>Titanic Survival Predictor</h2>

    <form method="POST">
        Passenger Class:
        <select name="Pclass">
            <option value="1">First Class</option>
            <option value="2">Second Class</option>
            <option value="3">Third Class</option>
        </select>

        Sex:
        <select name="Sex">
            <option value="female">Female</option>
            <option value="male">Male</option>
        </select>

        Age:
        <input type="number" name="Age" min="0" max="100"
               step="any" required>

        Siblings/Spouses:
        <input type="number" name="SibSp" min="0" max="10"
               required>

        Parents/Children:
        <input type="number" name="Parch" min="0" max="10"
               required>

        Fare:
        <input type="number" name="Fare" min="0" max="1000"
               step="any" required>

        Embarked:
        <select name="Embarked">
            <option value="S">Southampton</option>
            <option value="C">Cherbourg</option>
            <option value="Q">Queenstown</option>
        </select>

        <button type="submit">Predict Survival</button>
    </form>

    {% if prediction is not none %}
        <h3 class="result">{{ prediction }}</h3>
    {% endif %}

    {% if error %}
        <p class="error">{{ error }}</p>
    {% endif %}
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            age = float(request.form["Age"])
            pclass = int(request.form["Pclass"])
            sex = request.form["Sex"]
            sibsp = int(request.form["SibSp"])
            parch = int(request.form["Parch"])
            fare = float(request.form["Fare"])
            embarked = request.form["Embarked"]

            if not 0 <= age <= 100:
                raise ValueError("Age must be between 0 and 100.")

            if pclass not in [1, 2, 3]:
                raise ValueError("Invalid passenger class.")

            if sex not in ["male", "female"]:
                raise ValueError("Invalid sex.")

            if not 0 <= sibsp <= 10 or not 0 <= parch <= 10:
                raise ValueError("Invalid family count.")

            if not 0 <= fare <= 1000:
                raise ValueError("Invalid ticket fare.")

            if embarked not in ["S", "C", "Q"]:
                raise ValueError("Invalid boarding location.")

            passenger = pd.DataFrame([{
                "Pclass": pclass,
                "Sex": sex,
                "Age": age,
                "SibSp": sibsp,
                "Parch": parch,
                "Fare": fare,
                "Embarked": embarked
            }])

            result = int(model.predict(passenger)[0])

            if result == 1:
                prediction = "Passenger Survived!"
            else:
                prediction = "Passenger Did Not Survive."

        except (ValueError, KeyError) as e:
            error = str(e)

        except Exception:
            error = "Prediction failed. Check the model file."

    return render_template_string(
        HTML, prediction=prediction, error=error
    )


if __name__ == "__main__":
    print("Starting Titanic Flask Application...")
    app.run(debug=False)
