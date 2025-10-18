import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

# Initialize stemmer
ps = PorterStemmer()

# Text transformation function
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# Load model and vectorizer
tfidf = pickle.load(open('vectorizer.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))

# --- Page Configuration ---
st.set_page_config(page_title="Spam Classifier", page_icon="📩", layout="wide")

# --- Title and Description ---
st.title("📧 Email/SMS Spam Classifier")
st.markdown("### Detect whether a message is **Spam** or **Not Spam** instantly!")
st.write("Enter your message below to check its classification using a trained ML model.")

# --- Text Input Area ---
input_sms = st.text_area("✉️ Enter the message here:", height=120)

# --- Predict Button ---
if st.button('🔍 Predict'):
    if input_sms.strip() == "":
        st.warning("⚠️ Please enter a message to analyze.")
    else:
        # 1. preprocess
        transformed_sms = transform_text(input_sms)
        # 2. vectorize
        vector_input = tfidf.transform([transformed_sms])
        # 3. predict
        result = model.predict(vector_input)[0]

        # --- Display Result ---
        if result == 1:
            st.markdown(
                "<h2 style='color:red; text-align:center;'>🚨 Spam Message Detected!</h2>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<h2 style='color:green; text-align:center;'>✅ This Message is Clean!</h2>",
                unsafe_allow_html=True,
            )

# --- Footer ---
st.markdown("---")
st.caption("Developed with ❤️ using Streamlit and NLTK.")
