from django.shortcuts import render
import pickle
import numpy as np
import os

# Load model
model_path = os.path.join(os.path.dirname(__file__), 'model', 'electricity_model.pkl')
with open(model_path, 'rb') as file:
    model = pickle.load(file)

def home(request):
    result = None
    if request.method == 'POST':
        temperature = float(request.POST['temperature'])
        demand = float(request.POST['demand'])
        fuel_cost = float(request.POST['fuel_cost'])
        hour = float(request.POST['hour'])

        features = np.array([[temperature, demand, fuel_cost, hour]])
        prediction = model.predict(features)
        # Convert price from dollars to rupees (1 USD ≈ 83 INR)
        price_inr = prediction[0] * 83
        result = round(price_inr, 2)


    return render(request, 'predictor/home.html', {'result': result})
