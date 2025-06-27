import nltk
import pickle
import string
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import streamlit as st

# Initialize objects
nltk.download('stopwords')
nltk.download('punkt')
port_stemmer = PorterStemmer()

# Load pre-trained models
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# Function to clean text
def clean_text(text):
    # Tokenize the text
    tokens = word_tokenize(text)
    # Remove punctuation except for essential ones
    tokens = [char for char in tokens if char not in string.punctuation.replace(".", "")]
    # Remove stopwords and lowercase the text
    tokens = [word.lower() for word in tokens if word.lower() not in stopwords.words('english')]
    # Stem the words
    tokens = [port_stemmer.stem(word) for word in tokens]
    return " ".join(tokens)

# Function to detect suspicious patterns
def detect_spam_patterns(text):
    # Check for common spam keywords
    spam_keywords = [
        "win", "urgent", "lottery", "prize", "congratulations", "account locked", "refund",
        "delivery", "irs", "tax refund", "wells fargo", "apple id", "netflix", "suspended",
        "limited-time", "investment", "cryptocurrency", "gift card", "accident", "help", "emergency","restrictions","payment","loan approved","job offer","free coupon","verify","New Billing Statement","Your Family Needs Help","salary","call"
    ]
    if any(keyword in text.lower() for keyword in spam_keywords):
        return True
    # Check for numeric patterns with spam keywords
    if re.search(r"\d+ (bitcoin|btc|usd|tracking|amount|refund|fee)", text.lower()):
        return True
    return False

# Function to classify SMS
def classify_sms(message):
    # Detect suspicious patterns
    if detect_spam_patterns(message):
        return "Spam"
    
    # Preprocess and vectorize input
    cleaned_message = clean_text(message)
    vector_input = tfidf.transform([cleaned_message])

    # Predict with model
    result = model.predict(vector_input)

    # Return prediction
    return "Spam" if result == 1 else "Not Spam"

# Streamlit App
st.title("SMS Spam Classifier")
st.write("Enter an SMS message to classify it as Spam or Not Spam.")

# User input
input_sms = st.text_area("Enter your SMS message:")

if st.button("Classify"):
    if input_sms.strip() == "":
        st.warning("Please enter a message to classify.")
    else:
        prediction = classify_sms(input_sms)
        st.header(f"Prediction: {prediction}")
