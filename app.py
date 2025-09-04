import numpy as np
import pandas as pd
import pickle
from flask import Flask,request,render_template
from sklearn.preprocessing import StandardScaler
sclr = StandardScaler()


# loading model
model = pickle.load(open('model.pkl','rb'))

app = Flask(__name__)
@app.route('/')
def index():
    return  render_template('index.html')
@app.route("/predict",methods=['POST'])
def predict():
    Open  = request.form['Open']
    High = request.form['High']
    Low = request.form['Low']
    Adj_Close= request.form['Adj_Close']
    Volume = request.form['Volume']
    year = request.form['year']
    month = request.form['month']
    day  = request.form['day']

    features = np.array([[Open,High,Low,Adj_Close,Volume,year,month,day]])
    features = sclr.fit_transform(features)
    prediction = model.predict(features).reshape(1,-1)

    return render_template('index.html',output = prediction[0])


# main python
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
