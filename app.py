import streamlit as st
import  pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

fake = pd.read_csv("fake.csv")
true = pd.read_csv("true.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true], ignore_index=True)
data = data[["text", "label"]]

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(data["text"])
y = data["label"]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

st.title("Fake News Detection using Machine learning")

news = st.text_area("Enter the news article:")

if st.button("Predict"):
    if news.strip() == "":
        st.warning("Please enter a news text.")
    else:
        news_vectorized = vectorizer.transform([news])
        prediction = model.predict(news_vectorized)
        if prediction[0] == 1:
            st.success("The news is likely to be True.")
        else:
            st.error("The news is likely to be Fake.")
            
   

