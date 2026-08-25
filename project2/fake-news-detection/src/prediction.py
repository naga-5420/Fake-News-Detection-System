import os
import joblib
import numpy as np
import sys

# Import custom preprocessing module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import clean_text

def load_prediction_artifacts():
    """
    Load the saved best model and TF-IDF vectorizer.
    """
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    model_path = os.path.join(models_dir, 'best_model.pkl')
    vectorizer_path = os.path.join(models_dir, 'tfidf_vectorizer.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        return None, None
        
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        return model, vectorizer
    except Exception as e:
        print(f"Error loading model/vectorizer: {e}")
        return None, None

def predict_news(text):
    """
    Predict if the given text is Fake (0) or Real (1) news.
    Returns:
        prediction (int): 0 for Fake, 1 for Real
        probability (float): Confidence score (if model supports it)
        model_name (str): Name of the model used
    """
    if not text or len(text.strip()) == 0:
        return -1, 0.0, "None"
        
    model, vectorizer = load_prediction_artifacts()
    
    if model is None or vectorizer is None:
        return -1, 0.0, "Error: Models not found"
        
    # 1. Clean the input text
    cleaned_input = clean_text(text)
    
    # Handle case where cleaning removes everything
    if len(cleaned_input) == 0:
        return -1, 0.0, "Error: Text contains no valid words"
        
    # 2. Transform using saved TF-IDF Vectorizer
    vectorized_input = vectorizer.transform([cleaned_input])
    
    # 3. Predict the result
    prediction = model.predict(vectorized_input)[0]
    
    # 4. Get probability/confidence if supported
    probability = 0.0
    try:
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(vectorized_input)[0]
            probability = probabilities[prediction]
        elif hasattr(model, "decision_function"):
            # Normalize decision function for SVM (approximate probability)
            dec_func = model.decision_function(vectorized_input)[0]
            probability = 1 / (1 + np.exp(-dec_func)) if prediction == 1 else 1 - (1 / (1 + np.exp(-dec_func)))
    except Exception:
        pass # Model doesn't support probability estimation

    model_name = type(model).__name__
    
    return prediction, probability, model_name
