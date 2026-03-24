import streamlit as st
from fake_news_model import predict_news

st.set_page_config(page_title="Fake News Detector")

st.title("📰 Fake News Detector")
st.write("Enter any news headline or content to check if it's real or fake.")

user_input = st.text_area("Enter news text:")

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        prediction, confidence = predict_news(user_input)

        if prediction == 1:
            st.success(f"✅ Real News (Confidence: {confidence:.2f})")
        else:
            st.error(f"❌ Fake News (Confidence: {confidence:.2f})")