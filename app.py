import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
from datetime import datetime
from detector import detect_deepfake

st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🔍",
    layout="wide"
)

# Initialize history
if "history" not in st.session_state:
    st.session_state.history = []

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #101522;
    color: white;
}
.title {
    font-size: 45px;
    font-weight: bold;
    color: #70a5ff;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #aab7ca;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="title">🔍 DeepGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent DeepFake Detection System</div>',
    unsafe_allow_html=True
)

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    ["Image Detection", "Detection History", "About"]
)

st.sidebar.markdown("---")
st.sidebar.info("Powered by PyTorch and SigLIP")

# IMAGE DETECTION
if page == "Image Detection":

    st.header("Image Analysis")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("AI Analysis")

            if st.button(
                "Analyse Image",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Analysing image..."):
                    result = detect_deepfake(image)

                st.session_state.current_result = result

                st.session_state.history.append({
                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    ),
                    "Filename": uploaded_file.name,
                    "Prediction": result["prediction"],
                    "Confidence": result["confidence"]
                })

        if "current_result" in st.session_state:

            result = st.session_state.current_result

            st.divider()
            st.subheader("Detection Results")

            prediction = result["prediction"]

            if prediction == "Fake":
                st.error("⚠️ Likely AI-generated or manipulated")
            else:
                st.success("✅ Classified as likely real")

            col1, col2, col3 = st.columns(3)

            col1.metric("Prediction", prediction)

            col2.metric(
                "Confidence",
                f'{result["confidence"]}%'
            )

            col3.metric(
                "Fake Score",
                f'{result["fake_score"]}%'
            )

            # Probability chart
            st.subheader("📊 Prediction Probability")

            chart_data = pd.DataFrame({
                "Category": ["Fake", "Real"],
                "Probability": [
                    result["fake_score"],
                    result["real_score"]
                ]
            })

            col1, col2 = st.columns(2)

            col1.metric(
                "Fake Probability",
                f'{result["fake_score"]}%'
            )

            col2.metric(
                "Real Probability",
                f'{result["real_score"]}%'
            )

            fig = px.bar(
                chart_data,
                x="Category",
                y="Probability",
                color="Category",
                text="Probability",
                range_y=[0, 100],
                title="Fake vs Real Probability"
            )

            fig.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Download report
            report = f"""
DEEPGUARD AI - DETECTION REPORT

Date: {datetime.now()}

Prediction: {prediction}
Confidence: {result["confidence"]}%

Fake Score: {result["fake_score"]}%
Real Score: {result["real_score"]}%

DISCLAIMER:
This is an experimental AI prediction.
It is not definitive proof of authenticity.
"""

            st.download_button(
                "Download Detection Report",
                data=report,
                file_name="deepguard_report.txt",
                mime="text/plain"
            )

            st.warning(
                "AI predictions may be incorrect. "
                "Do not treat this result as proof of authenticity."
            )

# HISTORY
# HISTORY
elif page == "Detection History":

    st.header("📊 Detection Dashboard")
    st.write("Overview of previously analysed images.")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        # Dashboard statistics
        total = len(df)
        fake_count = (df["Prediction"] == "Fake").sum()
        real_count = (df["Prediction"] == "Real").sum()
        avg_confidence = df["Confidence"].mean()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Analysed", total)
        col2.metric("Fake Images", fake_count)
        col3.metric("Real Images", real_count)
        col4.metric("Average Confidence", f"{avg_confidence:.2f}%")

        st.divider()

        # Prediction distribution chart
        st.subheader("Detection Distribution")

        chart_data = pd.DataFrame({
            "Prediction": ["Fake", "Real"],
            "Count": [fake_count, real_count]
        })

        fig = px.pie(
            chart_data,
            names="Prediction",
            values="Count",
            title="Fake vs Real Image Distribution",
            hole=0.4
        )

        st.plotly_chart(fig, use_container_width=True)

        # History table
        st.subheader("Analysis Records")

        st.dataframe(
            df,
            use_container_width=True
        )

        # Download history
        st.download_button(
            "📥 Download History CSV",
            data=df.to_csv(index=False),
            file_name="deepguard_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

    else:

        st.info("No detection history available yet. Analyse an image first.")
# ABOUT
elif page == "About":

    st.header("About DeepGuard AI")

    st.write("""
    DeepGuard AI is an experimental deep-learning application
    designed to classify uploaded images as likely real or fake.

    Technology Stack:

    - Python
    - PyTorch
    - Hugging Face Transformers
    - SigLIP
    - Streamlit
    - Plotly
    - Pandas

    The application uses a pretrained image classification model.
    """)

    st.warning(
        "Predictions are probabilistic and should not be "
        "used as definitive authentication."
    )

st.divider()

st.caption("DeepGuard AI | Experimental DeepFake Detection")