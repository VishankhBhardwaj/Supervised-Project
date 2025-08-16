import streamlit as st
import joblib
model = joblib.load('spam_model.joblib')
vectorizer = joblib.load('vectorizer.joblib')

st.title("Spam Message Detector")
message = st.text_area('Enter your message here:')
if st.button('Predict'):
    if message:
        vect_message = vectorizer.transform([message])
        prediction = model.predict(vect_message)
        if prediction[0]==1:
             st.error("This message is Spam!")
        else:
            st.success("This message is Not Spam!")
    else:
        st.warning("Please enter a message.")