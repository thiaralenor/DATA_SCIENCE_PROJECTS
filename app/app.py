import sys
from pathlib import Path

import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.append(str(SRC_DIR))

from predict import predict_news


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="TruthLens",
    page_icon="📰",
    layout="centered"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

    /* ==============================
       PAGE BACKGROUND
       ============================== */

    .stApp {
        background:
            radial-gradient(
                circle at 10% 10%,
                rgba(139, 92, 246, 0.35),
                transparent 30%
            ),
            radial-gradient(
                circle at 90% 20%,
                rgba(219, 39, 119, 0.20),
                transparent 30%
            ),
            linear-gradient(
                135deg,
                #16052D,
                #241044,
                #32135B
            );
    }


    /* ==============================
       MAIN CONTAINER
       ============================== */

    .block-container {
        max-width: 850px;
        padding-top: 4rem;
        padding-bottom: 4rem;
    }


    /* ==============================
       HEADER
       ============================== */

    .header {
        text-align: center;
        margin-bottom: 35px;
    }


    .icon {
        font-size: 55px;
        margin-bottom: 5px;
    }


    .title {
        font-size: 48px;
        font-weight: 800;

        background: linear-gradient(
            90deg,
            #C4B5FD,
            #E9A8FF,
            #F9A8D4
        );

        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }


    .subtitle {
        color: #C8BAD8;
        font-size: 16px;
        margin-top: 5px;
    }


    /* ==============================
       INPUT
       ============================== */

    label {
        color: #E9D5FF !important;
        font-weight: 600 !important;
    }


    textarea {
        background: #1F1035 !important;

        color: #F5EDFF !important;

        border: 1px solid #8063A8 !important;

        border-radius: 18px !important;

        font-size: 16px !important;

        line-height: 1.6 !important;
    }


    textarea::placeholder {
        color: #9483A6 !important;
    }


    textarea:focus {
        border-color: #B99CFF !important;

        box-shadow:
            0 0 0 3px
            rgba(167, 139, 250, 0.2) !important;
    }


    /* ==============================
       BUTTON
       ============================== */

    .stButton > button {

        width: 100%;

        height: 55px;

        margin-top: 12px;

        border: none;

        border-radius: 15px;

        background: linear-gradient(
            90deg,
            #8B5CF6,
            #A855F7,
            #DB2777
        );

        color: white;

        font-size: 17px;

        font-weight: 700;

        transition: 0.25s;
    }


    .stButton > button:hover {
        transform: translateY(-2px);

        box-shadow:
            0 10px 30px
            rgba(168, 85, 247, 0.35);
    }


    /* ==============================
       RESULT
       ============================== */

    .result-container {

        margin-top: 35px;

        padding: 35px;

        text-align: center;

        border-radius: 25px;

        background: rgba(43, 21, 69, 0.9);

        border: 1px solid
            rgba(196, 181, 253, 0.18);
    }


    .result-title {

        color: #AFA0BF;

        font-size: 13px;

        letter-spacing: 2px;

        text-transform: uppercase;

        margin-bottom: 15px;
    }


    /* REAL */

    .real {

        color: #86EFAC;

        font-size: 55px;

        font-weight: 850;
    }


    /* FAKE */

    .fake {

        color: #FDA4AF;

        font-size: 55px;

        font-weight: 850;
    }


    /* ==============================
       CONFIDENCE
       ============================== */

    .confidence {

        margin-top: 15px;

        color: #C8BAD8;

        font-size: 15px;
    }


    .confidence-value {

        color: #D8B4FE;

        font-size: 28px;

        font-weight: 800;
    }


    /* ==============================
       FOOTER
       ============================== */

    .footer {

        margin-top: 45px;

        text-align: center;

        color: #81738E;

        font-size: 12px;
    }

</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="header">

    
         TruthLens:Fake News Detection Using Machine Learning
   

</div>
""", unsafe_allow_html=True)


# ============================================================
# ARTICLE INPUT
# ============================================================

article = st.text_area(
    "Paste your news article",
    height=300,
    placeholder="Paste the news article here..."
)


# ============================================================
# ANALYZE BUTTON
# ============================================================

if st.button("🔍 Analyze Article"):

    if not article.strip():

        st.warning("Please paste an article first.")

    else:

        with st.spinner("Analyzing article..."):

            prediction, confidence = predict_news(article)


        # Make sure prediction is uppercase

        prediction = str(prediction).upper()

        confidence_percent = confidence * 100


        # ====================================================
        # DISPLAY RESULT
        # ====================================================

        if prediction == "REAL":

            st.markdown(f"""
            <div class="result-container">

                
                    Prediction:  REAL
                
                    Confidence: {confidence_percent:.1f}%

            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-container">

                
                    Prediction:  FAKE       
               
                    Confidence {confidence_percent:.1f}%
               
            </div>
            """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">

    TruthLens: Fake News Detection MVP

</div>
""", unsafe_allow_html=True)