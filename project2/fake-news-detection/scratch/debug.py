import os
import joblib
import pandas as pd
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import load_data, preprocess_dataframe, clean_text

def debug_pipeline():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'news_dataset.csv')
    df = load_data(data_path)
    df_clean = preprocess_dataframe(df)
    
    print("1. Label Distribution:")
    print(df_clean['label'].value_counts())
    
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    model_path = os.path.join(models_dir, 'best_model.pkl')
    vectorizer_path = os.path.join(models_dir, 'tfidf_vectorizer.pkl')
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    print("\n2. Model & Vectorizer loaded:")
    print("Model:", type(model).__name__)
    print("Vectorizer vocab size:", len(vectorizer.vocabulary_))
    
    print("\n3. Testing Predictions on Samples:")
    samples = [
        "President signs new infrastructure bill into law today at the White House.",  # Should be real
        "Earth is actually flat, says new book with undeniable proof.",               # Should be fake
        "Scientists confirm that this July was the hottest month on record globally." # Should be real
    ]
    
    for s in samples:
        cleaned = clean_text(s)
        print(f"\nOriginal: {s}")
        print(f"Cleaned: '{cleaned}'")
        if not cleaned:
            print("WARNING: Cleaned text is empty!")
            continue
            
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        print(f"Vector sum: {vec.sum()}")
        print(f"Raw Prediction: {pred}")
        if hasattr(model, 'predict_proba'):
            print(f"Proba: {model.predict_proba(vec)}")
        elif hasattr(model, 'decision_function'):
            print(f"Decision Func: {model.decision_function(vec)}")

if __name__ == "__main__":
    debug_pipeline()
