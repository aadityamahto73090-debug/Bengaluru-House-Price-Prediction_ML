import os
import pandas as pd
import numpy as np
import pickle
from flask import Flask, render_template, request

app = Flask(__name__)

# Get absolute path of current file
base_path = os.path.dirname(__file__)

# Load dataset
data = pd.read_csv(os.path.join(base_path, "Cleaned_data.csv"))

# Load trained model
pipe = pickle.load(open(os.path.join(base_path, "RidgeModel.pkl"), "rb"))

@app.route('/')
def index():
    locations = sorted(data['location'].unique())
    return render_template('index.html', locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    location = request.form.get('location')
    bhk = int(request.form.get('bhk'))
    bath = int(request.form.get('bath'))
    total_sqft = float(request.form.get('total_sqft'))

    input_df = pd.DataFrame(
        [[location, total_sqft, bath, bhk]],
        columns=['location', 'total_sqft', 'bath', 'bhk']
    )

    prediction = pipe.predict(input_df)[0] * 1097.98

    return str(np.round(prediction, 2))

if __name__ == '__main__':
    app.run(debug=True, port=5001)