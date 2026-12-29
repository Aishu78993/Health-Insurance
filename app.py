import joblib
import pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)
model, columns = joblib.load("model.pkl")

PAGE = """
<h2>Insurance Cost Predictor</h2>
<form method="post">
  Age: <input name="age" type="number" required><br>
  BMI: <input name="bmi" type="number" step="0.1" required><br>
  Children: <input name="children" type="number" required><br>
  Sex: <select name="sex"><option>female</option><option>male</option></select><br>
  Smoker: <select name="smoker"><option>no</option><option>yes</option></select><br>
  Region: <select name="region"><option>northeast</option><option>northwest</option>
  <option>southeast</option><option>southwest</option></select><br>
  <button>Predict</button>
</form>
{% if result %}<h3>Predicted cost: {{ result }}</h3>{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        f = request.form
        row = dict.fromkeys(columns, 0)
        for name in ["age", "bmi", "children"]:
            row[name] = float(f[name])
        for name in ["sex", "smoker", "region"]:
            row[name + "_" + f[name]] = 1
        result = round(model.predict(pd.DataFrame([row]))[0], 2)
    return render_template_string(PAGE, result=result)

if __name__ == "__main__":
    app.run(debug=True)
