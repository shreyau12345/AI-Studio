# ==========================================================
# AI WRITING STUDIO
# Generative AI using GPT-2
# ==========================================================

# Install:
# pip install streamlit transformers torch pandas

import streamlit as st
import pandas as pd
from transformers import pipeline

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="AI Writing Studio",
    page_icon="✨",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.big-title{
    text-align:center;
    font-size:45px;
    font-weight:bold;
    color:#4F46E5;
}

.subtitle{
    text-align:center;
    font-size:18px;
    color:gray;
}

.feature-box{
    padding:15px;
    border-radius:15px;
    background:#f3f4f6;
    margin-bottom:10px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    "<div class='big-title'>✨ AI Writing Studio ✨</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Generate Stories, Blogs, Emails, Ads & More using Generative AI</div>",
    unsafe_allow_html=True
)

st.divider()

# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():
    return pipeline(
        "text-generation",
        model="gpt2"
    )

with st.spinner("Loading AI Writer..."):
    generator = load_model()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🎯 Writing Modes")

mode = st.sidebar.selectbox(
    "Select Mode",
    [
        "Story Writer",
        "Blog Writer",
        "Advertisement Writer",
        "Motivational Writer",
        "Email Writer"
    ]
)

max_length = st.sidebar.slider(
    "Output Length",
    50,
    250,
    120
)

# ==========================================================
# MODE PROMPTS
# ==========================================================

templates = {
    "Story Writer":
        "Write an interesting story about: ",

    "Blog Writer":
        "Write a blog paragraph about: ",

    "Advertisement Writer":
        "Create a catchy advertisement for: ",

    "Motivational Writer":
        "Write a motivational message about: ",

    "Email Writer":
        "Write a professional email regarding: "
}

# ==========================================================
# USER INPUT
# ==========================================================

st.header(f"📝 {mode}")

topic = st.text_input(
    "Enter Topic",
    "Artificial Intelligence"
)

# ==========================================================
# GENERATE
# ==========================================================

if st.button("🚀 Generate Content"):

    prompt = templates[mode] + topic

    with st.spinner("AI is writing..."):

        result = generator(
            prompt,
            max_length=max_length,
            do_sample=True,
            temperature=0.8,
            num_return_sequences=1
        )

    generated_text = result[0]["generated_text"]

    st.success("Content Generated Successfully!")

    st.subheader("📄 Generated Content")

    st.write(generated_text)

    # ======================================================
    # STATISTICS
    # ======================================================

    st.subheader("📊 Writing Analytics")

    words = len(generated_text.split())
    chars = len(generated_text)

    c1, c2, c3 = st.columns(3)

    c1.metric("Words", words)
    c2.metric("Characters", chars)
    c3.metric("Mode", mode)

    # ======================================================
    # DOWNLOAD
    # ======================================================

    st.download_button(
        "📥 Download Content",
        generated_text,
        file_name="generated_text.txt"
    )

# ==========================================================
# SAMPLE TOPICS
# ==========================================================

st.divider()

st.header("💡 Quick Topics")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("Artificial Intelligence")
    st.info("Smart Cities")

with col2:
    st.info("Online Education")
    st.info("Future Technology")

with col3:
    st.info("Healthy Lifestyle")
    st.info("Digital Marketing")

# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown("""
### 🤖 About the Project

This AI Writing Studio uses the GPT-2 Generative AI model to:

- Complete Sentences
- Generate Paragraphs
- Create Stories
- Write Advertisements
- Draft Emails
- Produce Motivational Content

Built using:
- Streamlit
- Hugging Face Transformers
- GPT-2
- Python
""")