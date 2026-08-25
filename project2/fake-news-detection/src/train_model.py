import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# Import custom preprocessing module
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import load_data, preprocess_dataframe, clean_text

def train_and_evaluate_models():
    print("1. Loading dataset...")
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'news_dataset.csv')
    df = load_data(data_path)
    
    if df is None:
        print("Failed to load data. Exiting.")
        return

    print("2. Preprocessing data...")
    df_clean = preprocess_dataframe(df)
    
    # We don't use 'id' as a predictive feature
    
    print("3. Cleaning text data (This might take a moment)...")
    # Apply text cleaning
    df_clean['cleaned_content'] = df_clean['content'].apply(clean_text)

    # Prepare X and y
    X = df_clean['cleaned_content'].values
    y = df_clean['label'].values

    print("4. Feature Extraction using TF-IDF...")
    # Configure TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1)
    X_vectorized = vectorizer.fit_transform(X)

    print("5. Splitting dataset into Train and Test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized, y, test_size=0.2, random_state=42, stratify=y
    )

    print("6. Training Machine Learning Models...")
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Support Vector Machine": SVC(kernel='linear', probability=True, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(random_state=42, n_estimators=100)
    }

    results = []
    best_f1 = -1
    best_model_name = ""
    best_model = None

    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1
        })
        
        # Select best model based on F1-Score
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    print("\n7. Model Evaluation Results:")
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    print(f"\n8. Best Model Selected: {best_model_name} (F1-Score: {best_f1:.4f})")

    # 9. Save Best Model and Vectorizer
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, 'best_model.pkl')
    vectorizer_path = os.path.join(models_dir, 'tfidf_vectorizer.pkl')
    
    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"\nModel and Vectorizer saved successfully to {models_dir}")

if __name__ == "__main__":
    train_and_evaluate_models()
