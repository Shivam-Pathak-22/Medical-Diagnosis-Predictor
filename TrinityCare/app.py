import os
from dotenv import load_dotenv
load_dotenv() # Load variables from .env file at the very top

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model # type: ignore
import logging
import webbrowser
import requests 

# Configure logging
logging.basicConfig(filename='app_errors.log', level=logging.DEBUG)

app = Flask(__name__)

# --- Helper Function for Tabular Data Prediction ---
def predict_tabular(model_name, values):
    base_path = os.path.dirname(__file__)
    
    model_map = {
        'diabetes': 'diabetes.pkl',
        'breast-cancer': 'breast_cancer.pkl',
        'heart': 'heart.pkl',
        'kidney': 'kidney.pkl',
        'liver': 'liver.pkl'
    }

    if model_name not in model_map:
        raise ValueError(f"Model '{model_name}' not recognized.")

    try:
        model_path = os.path.join(base_path, 'models', model_map[model_name])
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        values_np = np.asarray(values)
        prediction = model.predict(values_np.reshape(1, -1))[0]
        return prediction

    except FileNotFoundError:
        logging.error(f"❌ Model file not found for {model_name} at {model_path}")
        raise
    except Exception as e:
        logging.error(f"❌ Error during prediction for {model_name}: {str(e)}")
        raise

# --- Main Route to Render the UI ---
@app.route("/")
def home():
    return render_template('index.html')

# --- API Endpoint for ML Models (Tabular Data) ---
@app.route("/api/predict", methods=['POST'])
def predict_api():
    try:
        form_data = request.form.to_dict()
        model_name = form_data.pop('model_name', None)

        if not model_name:
            return jsonify({'status': 'error', 'message': 'model_name is required.'}), 400

        # --- Data Processing Logic ---
        if model_name == 'diabetes':
            feature_order = [
                'Polyuria', 'Polydipsia', 'sudden weight loss', 'weakness', 
                'Polyphagia', 'Genital thrush', 'visual blurring', 'Itching', 'Irritability', 
                'delayed healing', 'partial paresis', 'muscle stiffness', 'Alopecia', 'Obesity'
            ]
            mapper = {'no': 0, 'yes': 1}
            processed_values = [float(mapper.get(form_data.get(key, '').strip().lower(), form_data.get(key))) for key in feature_order]

        elif model_name == 'kidney':
            mapper = {'normal': 0, 'abnormal': 1, 'notpresent': 0, 'present': 1, 'no': 0, 'yes': 1}
            feature_order = ['age', 'bp', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr', 'bu', 'sc', 'pot', 'wc', 'htn', 'dm', 'cad', 'pe', 'ane']
            processed_values = [float(mapper.get(form_data.get(key, '').strip().lower(), form_data.get(key))) for key in feature_order]
        
        else: # For Heart, Liver, Cancer
            processed_values = [float(v) for v in form_data.values()]

        prediction = predict_tabular(model_name, processed_values)

        result_text = "No prediction result available."
        if model_name == 'breast-cancer':
            result_text = "High risk of Breast Cancer detected. Please consult a doctor." if prediction == 1 else "Great! No signs of Breast Cancer detected. You are healthy."
        elif model_name == 'diabetes':
            result_text = "High risk of Diabetes detected. Please consult a doctor." if prediction == 1 else "No signs of Diabetes detected. Keep up the good work!"
        elif model_name == 'heart':
            result_text = "High risk of a Heart condition detected. Medical attention is advised." if prediction == 1 else "No signs of a Heart condition detected. Keep monitoring your health."
        elif model_name == 'kidney':
            result_text = "High risk of Kidney disease suspected. Please consult a nephrologist." if prediction == 1 else "Kidney function appears normal. Keep hydrating and monitoring."
        elif model_name == 'liver':
            result_text = "Possible liver disorder detected. Medical evaluation needed." if prediction == 1 else "Liver appears to be normal. Keep maintaining a healthy diet."
        
        return jsonify({'status': 'success', 'result': result_text})

    except Exception as e:
        logging.error(f"API Error in /api/predict: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

# --- API Endpoint for Chatbot ---
@app.route("/api/chat", methods=['POST'])
def chat_api():
    API_KEY = os.environ.get("GEMINI_API_KEY")
    if not API_KEY:
        logging.error("GEMINI_API_KEY environment variable not set.")
        return jsonify({'status': 'error', 'message': 'Chat service is not configured. Missing API key.'}), 500

    try:
        data = request.json
        user_message = data.get('message')
        history = data.get('history', [])
        system_prompt = data.get('system_prompt')

        if not user_message:
            return jsonify({'status': 'error', 'message': 'No message provided.'}), 400

        history.append({"role": "user", "parts": [{"text": user_message}]})

        google_api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key={API_KEY}"
        
        payload = {
            "contents": history,
            "systemInstruction": {
                "parts": [{"text": system_prompt}]
            }
        }
        
        response = requests.post(google_api_url, json=payload, headers={'Content-Type': 'application/json'})
        response.raise_for_status() 
        
        result = response.json()
        
        if 'candidates' not in result:
            logging.error(f"Invalid API response: {result}")
            return jsonify({'status': 'error', 'message': 'Received an invalid response from the AI service.'}), 500
        
        ai_text = result['candidates'][0]['content']['parts'][0]['text']
        
        history.append({"role": "model", "parts": [{"text": ai_text}]})

        return jsonify({'status': 'success', 'response': ai_text, 'history': history})

    except requests.exceptions.RequestException as e:
        logging.error(f"Error calling Gemini API: {e}")
        return jsonify({'status': 'error', 'message': f"Failed to connect to AI service: {e}"}), 500
    except (KeyError, IndexError, Exception) as e:
        logging.error(f"Error processing chat: {e} - Response: {locals().get('response', 'N/A').text if locals().get('response') else 'No response'}")
        return jsonify({'status': 'error', 'message': 'Error processing AI response.'}), 500

# --- API Endpoint for Malaria Detection (Deep Learning) ---
@app.route("/api/malaria/predict", methods=['POST'])
def predict_malaria_api():
    try:
        if 'image' not in request.files:
            return jsonify({'status': 'error', 'message': 'No image file provided.'}), 400
        
        file = request.files['image']
        img = Image.open(file.stream).convert('RGB')
        
        # *** --- FIX --- ***
        # The new model expects 96x96 images
        img = img.resize((96, 96)) 
        img_array = np.asarray(img)
        img_array = img_array.reshape((1, 96, 96, 3)) # Update shape to 96x96
        # *** --- END FIX --- ***
        
        img_array = img_array.astype(np.float32) / 255.0

        model_path = os.path.join(os.path.dirname(__file__), "models", "malaria.h5")
        model = load_model(model_path)
        
        pred_val = model.predict(img_array)[0][0]
        prediction = 1 if pred_val > 0.5 else 0
        result_text = "Positive: Malaria detected in the cell image." if prediction == 0 else "Negative: The cell appears to be uninfected."
        return jsonify({'status': 'success', 'result': result_text})

    except Exception as e:
        logging.error(f"API Error in /api/malaria/predict: {str(e)}")
        return jsonify({'status': 'error', 'message': 'Failed to process image.'}), 500

# --- API Endpoint for Pneumonia Detection (Deep Learning) ---
@app.route("/api/pneumonia/predict", methods=['POST'])
def predict_pneumonia_api():
    try:
        if 'image' not in request.files:
            return jsonify({'status': 'error', 'message': 'No image file provided.'}), 400

        file = request.files['image']
        img = Image.open(file.stream).convert('RGB')
        
        # *** --- FIX --- ***
        # The new model expects 150x150 images
        img = img.resize((150, 150))
        img_array = np.asarray(img)
        img_array = img_array.reshape((1, 150, 150, 3)) # Update shape to 150x150
        # *** --- END FIX --- ***
        
        img_array = img_array.astype(np.float32) / 255.0

        model_path = os.path.join(os.path.dirname(__file__), "models", "pneumonia.h5")
        model = load_model(model_path)
        
        pred_val = model.predict(img_array)[0][0]
        prediction = 1 if pred_val > 0.5 else 0
        result_text = "Positive: Pneumonia detected in the X-Ray image. Please consult a doctor." if prediction == 1 else "Negative: No clear signs of Pneumonia detected in the X-Ray."
        return jsonify({'status': 'success', 'result': result_text})

    except Exception as e:
        logging.error(f"API Error in /api/pneumonia/predict: {str(e)}")
        return jsonify({'status': 'error', 'message': 'Failed to process image.'}), 500


if __name__ == '__main__':
   port = 5000
   url = f"http://127.0.0.1:{port}/"
   print(f"\n🚀 App is running! Open this link in your browser:\n{url}\n")
   webbrowser.open(url)
   app.run(debug=False, use_reloader=False, port=port)

