import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.preprocessing import load_data, preprocess_dataframe, clean_text
from src.prediction import predict_news, load_prediction_artifacts

# Set page configuration
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #1E3A8A; font-weight: bold; text-align: center; margin-bottom: 30px; }
    .sub-header { font-size: 1.5rem; color: #2563EB; font-weight: bold; margin-top: 20px; }
    .pred-box-real { background-color: #D1FAE5; color: #065F46; padding: 20px; border-radius: 10px; border-left: 5px solid #059669; font-size: 1.2rem; font-weight: bold; }
    .pred-box-fake { background-color: #FEE2E2; color: #991B1B; padding: 20px; border-radius: 10px; border-left: 5px solid #DC2626; font-size: 1.2rem; font-weight: bold; }
    .info-text { font-size: 1.1rem; color: #4B5563; }
</style>
""", unsafe_allow_html=True)

# Helper function to load dataset globally
@st.cache_data
def get_dataset():
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'news_dataset.csv')
    if os.path.exists(data_path):
        df = load_data(data_path)
        return preprocess_dataframe(df), df
    return None, None

df_clean, df_raw = get_dataset()

# Sidebar Navigation
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/330/330731.png", width=100)
st.sidebar.title("Navigation")
menu = ["Dashboard", "Dataset Overview", "NLP Analysis", "Model Performance", "Fake News Prediction", "About Project"]
selection = st.sidebar.radio("Go to", menu)

st.sidebar.markdown("---")
st.sidebar.info("Developed for Data Science & ML Course Project")

# 1. Dashboard
if selection == "Dashboard":
    st.markdown('<p class="main-header">📰 Fake News Detection Dashboard</p>', unsafe_allow_html=True)
    
    if df_clean is not None:
        col1, col2, col3, col4 = st.columns(4)
        
        total_articles = len(df_clean)
        fake_count = len(df_clean[df_clean['label'] == 0])
        real_count = len(df_clean[df_clean['label'] == 1])
        
        col1.metric("Total Articles", f"{total_articles:,}")
        col2.metric("Fake News", f"{fake_count:,}", f"{(fake_count/total_articles)*100:.1f}%", delta_color="inverse")
        col3.metric("Real News", f"{real_count:,}", f"{(real_count/total_articles)*100:.1f}%")
        
        model, _ = load_prediction_artifacts()
        if model:
            col4.metric("Active Model", type(model).__name__)
        else:
            col4.metric("Active Model", "Not Trained Yet")
            
        st.markdown('<p class="sub-header">Fake vs Real News Distribution</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.countplot(data=df_clean, x='label', palette=['#EF4444', '#10B981'], ax=ax)
        ax.set_xticklabels(['Fake News (0)', 'Real News (1)'])
        ax.set_ylabel('Count')
        ax.set_xlabel('')
        for p in ax.patches:
            ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='bottom')
        st.pyplot(fig)
    else:
        st.error("Dataset not found. Please ensure 'data/news_dataset.csv' exists.")

# 2. Dataset Overview
elif selection == "Dataset Overview":
    st.markdown('<p class="main-header">📊 Dataset Overview</p>', unsafe_allow_html=True)
    
    if df_raw is not None:
        st.write("### Raw Dataset Preview")
        st.dataframe(df_raw.head(20), use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("### Dataset Details")
            st.write(f"- **Total Rows:** {df_raw.shape[0]}")
            st.write(f"- **Total Columns:** {df_raw.shape[1]}")
            st.write(f"- **Duplicate Rows:** {df_raw.duplicated().sum()}")
            
        with col2:
            st.write("### Missing Values")
            missing_df = pd.DataFrame(df_raw.isnull().sum(), columns=['Missing Count'])
            st.dataframe(missing_df, use_container_width=True)
    else:
        st.error("Dataset not found.")

# 3. NLP Analysis
elif selection == "NLP Analysis":
    st.markdown('<p class="main-header">🧠 Natural Language Processing (NLP)</p>', unsafe_allow_html=True)
    
    st.write("### Text Preprocessing Workflow")
    st.markdown("""
    The model relies on clean text to make accurate predictions. Our NLP pipeline involves:
    1. **Lowercasing**: Converting all characters to lower case to treat 'Apple' and 'apple' identically.
    2. **Punctuation & Number Removal**: Stripping non-alphabetical characters to focus on words.
    3. **Tokenization**: Breaking down text into individual words (tokens).
    4. **Stopword Removal**: Removing common English words (like 'the', 'is', 'in') that add no predictive value.
    5. **Stemming (Porter Stemmer)**: Reducing words to their root form (e.g., 'running' -> 'run').
    """)
    
    st.write("### Feature Extraction: TF-IDF")
    st.markdown("""
    We use **Term Frequency-Inverse Document Frequency (TF-IDF)** to convert text to numerical data.
    - **TF (Term Frequency)**: Measures how frequently a term occurs in a document.
    - **IDF (Inverse Document Frequency)**: Measures how important a term is across all documents.
    - Result: Words that are frequent in one document but rare across the entire dataset get higher scores.
    """)
    
    st.info("💡 To see a full Bag of Words (BoW) demonstration, please refer to the Jupyter Notebook.")
    
    st.write("### Interactive Preprocessing Demo")
    demo_text = st.text_area("Enter text to see how it gets cleaned:", "The QUICK brown fox jumps over 13 lazy dogs!!")
    if demo_text:
        cleaned = clean_text(demo_text)
        st.code(f"Cleaned output: {cleaned}")

# 4. Model Performance
elif selection == "Model Performance":
    st.markdown('<p class="main-header">📈 Model Performance Comparison</p>', unsafe_allow_html=True)
    
    model, vectorizer = load_prediction_artifacts()
    if not model:
        st.warning("Models have not been trained yet. Please run `python src/train_model.py` to generate the models.")
    else:
        st.write("The models are evaluated using Accuracy, Precision, Recall, and F1-Score.")
        st.markdown("We prioritize **F1-Score** as it balances Precision and Recall, which is vital for classification tasks.")
        
        # We don't re-train here to save time, we just inform the user based on the generated models.
        # Ideally, metrics would be saved during training and loaded here.
        # For this Streamlit app, we will display a placeholder or run evaluation on the dataset directly.
        st.info(f"**Currently Active Best Model:** {type(model).__name__}")
        
        if st.button("Evaluate active model on the entire dataset"):
            if df_clean is not None:
                with st.spinner("Evaluating..."):
                    X = df_clean['content'].apply(clean_text)
                    X_vec = vectorizer.transform(X)
                    y_true = df_clean['label']
                    y_pred = model.predict(X_vec)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.4f}")
                    col2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.4f}")
                    col3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.4f}")
                    col4.metric("F1-Score", f"{f1_score(y_true, y_pred, zero_division=0):.4f}")
                    
                    st.write("### Confusion Matrix")
                    cm = confusion_matrix(y_true, y_pred)
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
                    ax.set_ylabel('Actual')
                    ax.set_xlabel('Predicted')
                    st.pyplot(fig)

# 5. Fake News Prediction
elif selection == "Fake News Prediction":
    st.markdown('<p class="main-header">🕵️‍♂️ Fake News Prediction</p>', unsafe_allow_html=True)
    
    st.markdown('<p class="info-text">Enter the content or headline of a news article below to predict its authenticity.</p>', unsafe_allow_html=True)
    
    user_input = st.text_area("Enter news article/headline here...", height=200)
    
    if st.button("Predict", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text to predict.")
        else:
            with st.spinner("Analyzing text patterns..."):
                prediction, probability, model_name = predict_news(user_input)
                
                if model_name.startswith("Error"):
                    st.error(f"Prediction failed: {model_name}")
                elif prediction == -1:
                    st.warning("Could not extract meaningful text for prediction. Please provide more descriptive text.")
                else:
                    st.markdown("---")
                    st.write(f"**Model Used:** {model_name}")
                    
                    if prediction == 0:
                        st.markdown(f'<div class="pred-box-fake">Prediction: FAKE NEWS</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="pred-box-real">Prediction: REAL NEWS</div>', unsafe_allow_html=True)
                        
                    if probability > 0.0:
                        st.write(f"**Confidence/Probability Score:** {probability:.2%}")
                    
                    st.markdown("---")
                    st.caption("⚠️ **Disclaimer:** This prediction is based on patterns learned from the training dataset and should not be treated as definitive fact verification. It is an ML probability assessment, not an absolute truth.")

# 6. About Project
elif selection == "About Project":
    st.markdown('<p class="main-header">ℹ️ About Project</p>', unsafe_allow_html=True)
    
    with open(os.path.join(os.path.dirname(__file__), 'README.md'), 'r', encoding='utf-8') as f:
        readme_content = f.read()
    
    st.markdown(readme_content)

