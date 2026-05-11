from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np


model = joblib.load('fertilizer_model.pkl')
model_cols = joblib.load('model_columns.pkl')

print(f"--- VÉRIFICATION AU DÉMARRAGE ---")
print(f"Colonnes chargées dans app.py : {len(model_cols)}")
# Cette ligne suivante va extraire le nombre de features attendues par XGBoost lui-même
try:
    expected = model.get_booster().feature_names
    print(f"Le modèle XGBoost attend officiellement : {len(expected)} colonnes")
except:
    print("Impossible de lire les feature_names directement, on se fie à model_cols")
print(f"---------------------------------")

app = Flask(__name__)

# Chargement des fichiers
model = joblib.load('fertilizer_model.pkl')
le = joblib.load('label_encoder.pkl')
model_cols = joblib.load('model_columns.pkl')

# Profils NPK pour le calcul des scores
TARGET_NPK = {
    '14-35-14': [14, 35, 14], '20-20': [20, 20, 0], '28-28': [28, 28, 0],
    '10-26-26': [10, 26, 26], '17-17-17': [17, 17, 17], 'Urea': [46, 0, 0], 'DAP': [18, 46, 0]
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # 1. Initialiser toutes les colonnes à 0 (selon ton diagnostic de 34 colonnes)
        input_dict = {col: 0.0 for col in model_cols}

        # 2. Remplir les données numériques de base
        # Attention : bien vérifier l'orthographe (Phosphorous vs Phosphorus)
        input_dict['Temperature'] = float(data.get('Temperature', 0))
        input_dict['Humidity'] = float(data.get('Humidity', 0))
        input_dict['Moisture'] = float(data.get('Moisture', 0))
        input_dict['Nitrogen'] = float(data.get('Nitrogen', 0))
        input_dict['Phosphorous'] = float(data.get('Phosphorous', 0))
        input_dict['Potassium'] = float(data.get('Potassium', 0))

        # 3. Feature Engineering
        input_dict['N_P_ratio'] = input_dict['Nitrogen'] / (input_dict['Phosphorous'] + 1)
        input_dict['P_K_ratio'] = input_dict['Phosphorous'] / (input_dict['Potassium'] + 1)
        input_dict['N_K_ratio'] = input_dict['Nitrogen'] / (input_dict['Potassium'] + 1)
        input_dict['Total_NPK'] = input_dict['Nitrogen'] + input_dict['Potassium'] + input_dict['Phosphorous']
        input_dict['Temp_Humidity_Index'] = input_dict['Temperature'] * input_dict['Humidity']

        # 4. Calcul des 7 SCORES (Uniquement 'score_', pas de 'dist_')
        for engrais, values in TARGET_NPK.items():
            diff = abs(input_dict['Nitrogen'] - values[0]) + \
                   abs(input_dict['Phosphorous'] - values[1]) + \
                   abs(input_dict['Potassium'] - values[2])
            
            col_name = f'score_{engrais}'
            if col_name in input_dict:
                input_dict[col_name] = diff

        # 5. Mapping des catégories (One-Hot)
        # On s'assure de matcher l'orthographe exacte (ex: Clayey)
        soil = data.get('Soil Type', '')
        crop = data.get('Crop Type', '')
        
        if f'Soil Type_{soil}' in input_dict:
            input_dict[f'Soil Type_{soil}'] = 1.0
        if f'Crop Type_{crop}' in input_dict:
            input_dict[f'Crop Type_{crop}'] = 1.0

        # 6. Reconstruction du vecteur final (Ordre strict de 1 à 34)
        final_features = [input_dict[col] for col in model_cols]
        final_array = np.array([final_features], dtype=float)

        # 7. Prédiction
        prediction = model.predict(final_array)
        res_text = le.inverse_transform(prediction)[0]
        
        return jsonify({"status": "success", "recommendation": res_text})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)