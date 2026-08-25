import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import os

# Automatically download required NLTK resources silently
try:
    nltk.download('stopwords', quiet=True)
except Exception:
    pass

try:
    nltk.download('punkt', quiet=True)
except Exception:
    pass
    
try:
    nltk.download('punkt_tab', quiet=True)
except Exception:
    pass

def load_data(filepath):
    """
    Load dataset from a CSV or Excel file.
    If 'Fake.csv' and 'True.csv' structure is found instead, combine them.
    """
    try:
        # For simplicity in this project, we assume a single combined dataset
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filepath.endswith('.xlsx'):
            df = pd.read_excel(filepath)
        else:
            raise ValueError("Unsupported file format. Please provide .csv or .xlsx")
        
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def preprocess_dataframe(df):
    """
    Preprocess the raw dataframe:
    - Handle missing values safely
    - Remove duplicate records
    - Combine 'title' and 'text' into a single 'content' column
    """
    if df is None:
        return None
        
    df_clean = df.copy()
    
    # 5. Check missing values (Printed in notebook, handled here)
    # 6. Handle missing values safely: fillna with empty string for text columns
    if 'title' in df_clean.columns:
        df_clean['title'] = df_clean['title'].fillna('')
    if 'text' in df_clean.columns:
        df_clean['text'] = df_clean['text'].fillna('')
    if 'author' in df_clean.columns:
        df_clean['author'] = df_clean['author'].fillna('')

    # 7. Remove duplicate records
    df_clean = df_clean.drop_duplicates()

    # 9. Combine title and article text into one text field called 'content'
    if 'title' in df_clean.columns and 'text' in df_clean.columns:
        df_clean['content'] = df_clean['title'] + " " + df_clean['text']
    elif 'text' in df_clean.columns:
        df_clean['content'] = df_clean['text']
    else:
        raise KeyError("Dataset must contain at least a 'text' column.")

    # 11. Convert labels to numeric (if not already): Fake = 0, Real = 1
    # Assuming label is already 0/1 in our dataset, but handling 'Fake'/'Real' strings if present
    if 'label' in df_clean.columns:
        if df_clean['label'].dtype == object:
            df_clean['label'] = df_clean['label'].map({'Fake': 0, 'Real': 1, 'fake': 0, 'real': 1})
    
    return df_clean

def clean_text(text):
    """
    Perform NLP Text Cleaning:
    1. Convert text to lowercase
    2. Remove punctuation
    3. Remove numbers
    4. Remove extra whitespace
    5. Tokenize text (handled by split/regex here or nltk)
    6. Remove English stopwords using NLTK
    7. Apply stemming
    """
    if not isinstance(text, str):
        return ""

    # 1. Convert text to lowercase
    text = text.lower()
    
    # 2 & 3. Remove punctuation and numbers
    # Keep only alphabetical characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # 4. Remove extra whitespace and tokenize implicitly
    words = text.split()
    
    # 6. Remove English stopwords using NLTK
    try:
        stop_words = set(stopwords.words('english'))
    except:
        stop_words = set() # Fallback if download fails
        
    # 7. Apply stemming
    port_stem = PorterStemmer()
    
    cleaned_words = [port_stem.stem(word) for word in words if word not in stop_words]
    
    # 8. Return cleaned text
    return " ".join(cleaned_words)
