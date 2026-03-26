from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

R = 78  # 🔴 change this

model = None
df = None

def generate_dataset():
    global df

    X = np.arange(1, 11).reshape(-1, 1)
    noise = np.random.randint(-5, 6, size=(10, 1))
    Y = (R * X) + noise

    if R % 2 == 0:
        Y = Y + (R / 2)
    else:
        Y = Y - (R / 3)

    df = pd.DataFrame({'X': X.flatten(), 'Y': Y.flatten()})
    df.to_csv("dataset.csv", index=False)

    return X, Y


@app.route('/')
def home():
    global df
    if df is None:
        generate_dataset()

    return render_template("index.html", roll=R, data=df.values)


@app.route('/train')
def train():
    global model
    X, Y = generate_dataset()

    model = LinearRegression()
    model.fit(X, Y)

    slope = round(model.coef_[0][0], 2)
    intercept = round(model.intercept_[0], 2)

    return render_template("train.html", slope=slope, intercept=intercept)


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    global model
    result = None

    if request.method == 'POST':
        x = float(request.form['x'])
        if model:
            result = round(model.predict([[x]])[0][0], 2)

    return render_template("predict.html", result=result)


if __name__ == '__main__':
    app.run(debug=True, port=5002)
