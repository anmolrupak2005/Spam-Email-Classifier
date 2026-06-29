import streamlit as st
import joblib

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="AI Spam Email Classifier",
    page_icon="📧",
    layout="wide"
)

# ------------------ LOAD MODEL ------------------
try:
    model = joblib.load("model/model.pkl")
    vectorizer = joblib.load("model/vectorizer.pkl")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(to right,#eef2ff,#ffffff);
}

.header{
    background: linear-gradient(90deg,#4f46e5,#7c3aed);
    padding:30px;
    border-radius:15px;
    color:white;
    text-align:center;
    margin-bottom:30px;
}

.title{
    font-size:42px;
    font-weight:bold;
}

.subtitle{
    font-size:18px;
}

.box{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 2px 10px rgba(0,0,0,0.1);
}

.result-good{
    background:#d1fae5;
    color:#065f46;
    padding:20px;
    border-radius:10px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
}

.result-bad{
    background:#fee2e2;
    color:#991b1b;
    padding:20px;
    border-radius:10px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:30px;
}

.stButton>button{
    width:100%;
    height:55px;
    border-radius:10px;
    font-size:18px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------
st.markdown("""
<div class="header">
<div class="title">📧 AI Spam Email Classifier</div>
<div class="subtitle">
Machine Learning Based Email & SMS Spam Detection System
</div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([2,1])

# ------------------ LEFT SIDE ------------------
with left:

    st.markdown('<div class="box">', unsafe_allow_html=True)

    st.subheader("✉️ Enter Your Message")

    message = st.text_area(
        "",
        height=220,
        placeholder="Type or paste your email/message here..."
    )

    if st.button("🔍 Predict"):

        if message.strip() == "":
            st.warning("Please enter a message.")

        else:
            transformed = vectorizer.transform([message])

            prediction = model.predict(transformed)

            probability = model.predict_proba(transformed)

            confidence = probability.max() * 100

            st.write("")

            if prediction[0] == 1:

                st.markdown(f"""
                <div class="result-bad">
                🚨 SPAM MESSAGE
                <br><br>
                Confidence : {confidence:.2f}%
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown(f"""
                <div class="result-good">
                ✅ NOT SPAM
                <br><br>
                Confidence : {confidence:.2f}%
                </div>
                """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ------------------ RIGHT SIDE ------------------
with right:

    st.markdown("""
<div class="box">
<h3>📌 Example Spam</h3>

Congratulations!

You have won ₹50,000.

Click the link below to claim your reward.

</div>
""", unsafe_allow_html=True)

    st.write("")

    st.markdown("""
<div class="box">
<h3>📌 Example Not Spam</h3>

Hi Anmol,

Can we meet tomorrow at 10:00 AM regarding the internship project?

Thanks.

</div>
""", unsafe_allow_html=True)

    st.write("")

    st.markdown("""
<div class="box">
<h3>🤖 Model Details</h3>

✅ Algorithm : Multinomial Naive Bayes

✅ Vectorizer : TF-IDF

✅ Language : Python

✅ Framework : Streamlit

</div>
""", unsafe_allow_html=True)

# ------------------ METRICS ------------------
st.write("")

c1,c2,c3 = st.columns(3)

with c1:
    st.metric("Accuracy","96.86%")

with c2:
    st.metric("Dataset","5572 SMS")

with c3:
    st.metric("Algorithm","Naive Bayes")

st.markdown("""
<div class="footer">

Built by <b>Anmol Rupak</b>

Machine Learning Internship Project

</div>
""", unsafe_allow_html=True)