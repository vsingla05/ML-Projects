import pickle
from flask import Flask, jsonify, render_template, request
import pandas as pd

df = pd.read_csv('./Datasets/Cleaned Car.csv')
model = pickle.load(open('car_model.pkl', 'rb'))

app = Flask(__name__)

@app.route('/')
def index():
    companies = df['company'].unique()
    names = sorted(df['name'].unique())
    year = sorted(df['year'].unique())
    fuel_type = df['fuel_type'].unique()
    return render_template('index.html', companies=companies, names=names, years=year, fuel_type=fuel_type)

@app.route('/predict', methods=['POST'])
def predict():

        company = request.form.get('company')
        name = request.form.get('car_model')
        year = request.form.get('year')
        fuel_type = request.form.get('fuel_type')
        kms_driven = int(request.form.get('kilo_driven'))  

        print("Received Data:", company, name, year, fuel_type, kms_driven)

        data = pd.DataFrame([[company, name, year, fuel_type, kms_driven]], 
                    columns=['company', 'name', 'year', 'fuel_type', 'kilo_driven'])
        prediction = model.predict(data)

        return jsonify({"price": float(prediction[0])})
    

if __name__ == '__main__':
    app.run(debug=True)