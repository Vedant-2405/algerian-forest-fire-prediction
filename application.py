import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb

from flask import Flask, request, jsonify, render_template

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
app = Flask(__name__)
lasso_model = pickle.load(open('wine+quality/lasso.pickle','rb'))
standard_scaling= pickle.load(open('wine+quality/scaler.pickle','rb'))

@app.route("/")
def index():
    return render_template('home.html')
@app.route("/predict_data", methods =['GET', 'POST']) 
def predict_data():
    if request.method =="POST":
        Temperature =float(request.form.get('Temperature'))
        RH= float(request.form.get('RH'))
        Ws= float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC= float(request.form.get('FFMC'))
        DMC=float(request.form.get('DMC'))
        DC= float(request.form.get('DC'))
        ISI = float(request.form.get('ISI'))
        BUI = float(request.form.get('BUI'))

        new_scaled_data = standard_scaling.transform([[Temperature, RH, Ws, Rain,FFMC, DMC, DC, ISI, BUI]])
        result  = lasso_model.predict(new_scaled_data)
        return render_template("home.html", result = result[0])
    else:
        return render_template("home.html")




if __name__ == "__main__":
    app.run(debug = True, host= "0.0.0.0")