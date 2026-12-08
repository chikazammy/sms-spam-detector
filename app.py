import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = [
    ("Congratulations! You have won $1000, click here to claim ", "SPAM"),
    ("Free entry to win cash, text WIN to 12345", "SPAM"),
    ("You have won a free iPhone , call now", "SPAM"),
    ("Urgent! Your account will be blocked, verify now", "SPAM"),
    ("Get cheap loan now, no documents needed", "SPAM"),
    ("Hey, are you coming for class today?", "NOT SPAM"),
    ("Please bring my book tomorrow", "NOT SPAM"),
    ("Mummy said we should come home early", "NOT SPAM"),
    ("What time is the assignment due?", "NOT SPAM"),
    ("Happy birthday, hope you enjoy your day", "NOT SPAM"),
    ("Can you send me the notes from yesterday?", "NOT SPAM"),
    ("Let's meet at the library by 2pm", "NOT SPAM"),
]

texts = [m[0] for m in messages]
labels = [m[1] for m in messages]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)

st.title(" SMS Spam Detector")
st.write(" Type any SMS message, It will predict if SPAM or NOT SPAM")

user_msg = st.text_area("Enter SMS message here:")

if st.button("Check Message"):
    if user_msg.strip() == "":
        st.warning("Please type a message first")
    else:
        #Convert the new message to numbers and predict
        X_new = vectorizer.transform([user_msg])
        prediction = model.predict(X_new)[0]

        if prediction == "SPAM":
            st.error("This is SPAM!")
        else:
            st.success("This is NOT SPAM - it is safe")