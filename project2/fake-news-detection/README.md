# Fake News Detection System using Machine Learning & NLP

## Objective
The objective of this project is to build an end-to-end Machine Learning and Natural Language Processing (NLP) pipeline to accurately classify news articles as FAKE NEWS or REAL NEWS. 

## Problem Statement
The rapid spread of misinformation and fake news on digital platforms is a significant problem. Identifying such news manually is difficult and time-consuming. This project automates the detection of fake news using ML classifiers trained on textual data.

## Proposed Solution
We propose a complete workflow starting from data ingestion, text preprocessing (cleaning, tokenization, stopword removal, stemming), feature extraction using TF-IDF, model training, evaluation, and an interactive prediction module built with Streamlit.

## Technologies Used
- **Programming Language:** Python 3
- **Data Manipulation:** Pandas, NumPy
- **NLP Library:** NLTK
- **Machine Learning:** Scikit-learn
- **Data Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Notebook Environment:** Jupyter Notebook

## Dataset Description
The dataset contains a collection of news articles labeled as Fake or Real.
**Columns:**
- `id`: Unique identifier for the news article (Ignored during training).
- `title`: The title of the news article.
- `text`: The main body/content of the news article.
- `author`: The author of the news article.
- `label`: The target variable where `0` represents Fake News and `1` represents Real News.

## NLP Preprocessing Steps
1. **Handling Missing Values:** Missing authors or titles are replaced with empty strings. Title and Text are combined into a single feature for maximum information.
2. **Lowercasing:** Converting all text to lowercase to ensure uniformity.
3. **Punctuation & Number Removal:** Stripping out special characters and digits.
4. **Tokenization:** Splitting the text into individual words.
5. **Stopword Removal:** Removing common English stopwords (e.g., "the", "is", "in") using NLTK to reduce noise.
6. **Stemming:** Reducing words to their root or base form using PorterStemmer (e.g., "running" becomes "run").

## Feature Extraction
- **TF-IDF Vectorization:** We use Term Frequency-Inverse Document Frequency (TF-IDF) to convert the cleaned text into numerical features, capturing the importance of a word in a document relative to the entire corpus.
- **Bag of Words (BoW):** Demonstrated conceptually in the notebook but TF-IDF is used for the final pipeline.

## Machine Learning Algorithms
We train and compare four classification models:
1. Multinomial Naive Bayes
2. Logistic Regression
3. Support Vector Machine (SVM)
4. Random Forest Classifier

## System Architecture / Project Modules
- `data/`: Contains the sample `news_dataset.csv`.
- `notebooks/`: Contains the exploratory and educational Jupyter Notebook `fake_news_detection_analysis.ipynb`.
- `src/preprocessing.py`: Modular script for data cleaning and NLP preprocessing.
- `src/train_model.py`: Script to load data, extract features, train models, evaluate, and save the best model and vectorizer.
- `src/prediction.py`: Modular script to make predictions on new input.
- `app.py`: The main Streamlit web application.
- `models/`: Stores the trained `.pkl` files (Best Model and TF-IDF Vectorizer).

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Model Comparison
The models are compared primarily on the F1-Score to balance Precision and Recall, which is crucial for imbalanced classification tasks or when both False Positives and False Negatives have a cost. 

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Ensure NLTK stopwords are downloaded, the scripts handle this automatically).*

### 2. How to run the notebook
```bash
jupyter notebook notebooks/fake_news_detection_analysis.ipynb
```

### 3. How to train the models
Execute the training script from the root directory to train models and generate `.pkl` files:
```bash
python src/train_model.py
```

### 4. How to run Streamlit
To launch the interactive web application, run:
```bash
streamlit run app.py
```

## Example Prediction
**Input text:** "Breaking: Alien spaceship lands in Central Park and offers free pizza."
**Expected Output:** Prediction: FAKE NEWS 

## Advantages
- Fast, automated classification of text.
- Easy to use via the Streamlit web interface.
- Extensible pipeline that can accommodate new ML/DL models.

## Limitations
- **Dataset Dependent:** The model only learns patterns present in the training data.
- **Not Absolute Truth:** The prediction is based on statistical NLP patterns, not factual verification.
- **Sarcasm/Satire:** Standard ML struggles to detect nuanced satire.

## Future Enhancements
- Integration of Deep Learning models like LSTM or Transformer-based models (BERT) for contextual understanding.
- Web scraping to fetch live news articles for prediction.
- Multilingual support for global news analysis.

## Conclusion
This project successfully demonstrates a full Data Science workflow for text classification, proving the efficacy of classical ML and TF-IDF in detecting patterns indicative of fake news.
