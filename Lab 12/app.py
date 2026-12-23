
from flask import Flask, request, render_template_string
import pandas as pd
import joblib

app = Flask(__name__)

# Load saved model
model = joblib.load("insurance_model.pkl")

# Model feature columns from Lab 11
FEATURE_COLUMNS = [
    "age", "sex_male", "bmi", "children",
    "smoker_yes", "region_northwest",
    "region_southeast", "region_southwest"
]

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Insurance Cost Predictor</title>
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
    <h2>Insurance Cost Predictor</h2>

    <form method="POST">
        Age:
        <input type="number" name="age" min="18" max="64"
               value="{{ values.get('age', '') }}" required>

        Sex:
        <select name="sex" required>
            <option value="female"
            {% if values.get('sex', 'female') == 'female' %}selected{% endif %}>
            Female</option>
            <option value="male"
            {% if values.get('sex') == 'male' %}selected{% endif %}>
            Male</option>
        </select>

        BMI:
        <input type="number" name="bmi" min="0.1" max="60"
               step="0.01" value="{{ values.get('bmi', '') }}" required>

        Children:
        <input type="number" name="children" min="0" max="5"
               value="{{ values.get('children', '') }}" required>

        Smoker:
        <select name="smoker" required>
            <option value="no"
            {% if values.get('smoker', 'no') == 'no' %}selected{% endif %}>
            No</option>
            <option value="yes"
            {% if values.get('smoker') == 'yes' %}selected{% endif %}>
            Yes</option>
        </select>

        Region:
        <select name="region" required>
            {% for r in ['northeast', 'northwest', 'southeast', 'southwest'] %}
            <option value="{{ r }}"
            {% if values.get('region', 'northeast') == r %}selected{% endif %}>
            {{ r.title() }}</option>
            {% endfor %}
        </select>

        <button type="submit">Predict Insurance Charges</button>
    </form>

    {% if prediction is not none %}
        <h3 class="result">
            Predicted Charges: {{ "%.2f"|format(prediction) }}
        </h3>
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
    values = {}

    if request.method == "POST":
        values = request.form.to_dict()

        try:
            age = int(values["age"])
            bmi = float(values["bmi"])
            children = int(values["children"])
            sex = values["sex"]
            smoker = values["smoker"]
            region = values["region"]

            if not 18 <= age <= 64:
                raise ValueError("Age must be between 18 and 64.")

            if not 0 < bmi <= 60:
                raise ValueError("Enter a valid BMI (0 to 60).")

            if not 0 <= children <= 5:
                raise ValueError("Children must be between 0 and 5.")

            if sex not in ["male", "female"]:
                raise ValueError("Invalid sex selected.")

            if smoker not in ["yes", "no"]:
                raise ValueError("Invalid smoker selection.")

            if region not in [
                "northeast", "northwest",
                "southeast", "southwest"
            ]:
                raise ValueError("Invalid region selected.")

            data = {
                "age": age,
                "sex_male": int(sex == "male"),
                "bmi": bmi,
                "children": children,
                "smoker_yes": int(smoker == "yes"),
                "region_northwest": int(region == "northwest"),
                "region_southeast": int(region == "southeast"),
                "region_southwest": int(region == "southwest")
            }

            columns = list(
                getattr(model, "feature_names_in_", FEATURE_COLUMNS)
            )

            input_data = pd.DataFrame([data]).reindex(
                columns=columns, fill_value=0
            )

            prediction = float(model.predict(input_data)[0])

        except (ValueError, KeyError, TypeError) as e:
            error = str(e)

        except Exception:
            error = "Prediction failed. Please check the model and inputs."

    return render_template_string(
        HTML, prediction=prediction, error=error, values=values
    )

if __name__ == "__main__":
    app.run(debug=False)
