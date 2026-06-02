# ==========================================================
# AI Language Detective
# Understanding Human Language with BERT
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer, BertModel

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="AI Language Detective",
    page_icon="🕵️",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main {
    background-color: #f8f9fa;
}

.token-box{
    padding:10px;
    margin:5px;
    border-radius:10px;
    background:#eef2ff;
    text-align:center;
    font-weight:bold;
}

.metric-card{
    padding:20px;
    border-radius:15px;
    background:white;
    box-shadow:0px 3px 10px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# HEADER
# ==========================================================

st.title("🕵️ AI Language Detective")
st.subheader("How BERT Understands Human Language")

st.markdown("""
Enter a customer review and watch how an AI model breaks it apart,
converts it into numbers, and understands its meaning.
""")

# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased")
    return tokenizer, model

tokenizer, model = load_model()

# ==========================================================
# INPUT
# ==========================================================

review = st.text_area(
    "Enter Review",
    "The product is very good and easy to use."
)

# ==========================================================
# ANALYZE
# ==========================================================

if st.button("🔍 Investigate Sentence"):

    st.success("Case Opened! AI Detective is analyzing...")

    # ------------------------------------------------------
    # TOKENIZATION
    # ------------------------------------------------------

    st.header("📖 Step 1: Sentence Breakdown")

    tokens = tokenizer.tokenize(review)

    cols = st.columns(min(len(tokens), 8))

    for i, token in enumerate(tokens):
        cols[i % len(cols)].markdown(
            f"<div class='token-box'>{token}</div>",
            unsafe_allow_html=True
        )

    # ------------------------------------------------------
    # TOKEN IDS
    # ------------------------------------------------------

    st.header("🔢 Step 2: Convert Words into Numbers")

    encoded = tokenizer(
        review,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    ids = encoded["input_ids"][0]

    token_df = pd.DataFrame({
        "Token": tokenizer.convert_ids_to_tokens(ids),
        "Token ID": ids.tolist()
    })

    st.dataframe(token_df, use_container_width=True)

    # ------------------------------------------------------
    # AI THINKING
    # ------------------------------------------------------

    st.header("🧠 Step 3: AI Thinking Process")

    with st.spinner("BERT is thinking..."):
        with torch.no_grad():
            outputs = model(**encoded)

    hidden = outputs.last_hidden_state

    st.success("Understanding Complete!")

    # ------------------------------------------------------
    # METRICS
    # ------------------------------------------------------

    st.header("📊 Sentence Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Words", len(review.split()))
    c2.metric("Tokens", len(tokens))
    c3.metric("Characters", len(review))
    c4.metric("Embedding Size", hidden.shape[2])

    # ------------------------------------------------------
    # EMBEDDING VISUALIZATION
    # ------------------------------------------------------

    st.header("📈 AI Brain Signals")

    cls = hidden[:,0,:].numpy()[0]

    chart_df = pd.DataFrame({
        "Dimension": range(100),
        "Value": cls[:100]
    })

    st.line_chart(
        chart_df.set_index("Dimension")
    )

    # ------------------------------------------------------
    # INTERPRETATION
    # ------------------------------------------------------

    st.header("📝 Investigation Report")

    st.info(f"""
    Review Analyzed:
    
    "{review}"

    Findings:
    - The sentence was split into {len(tokens)} tokens.
    - Tokens were converted into numerical IDs.
    - BERT processed each token using neural networks.
    - A contextual representation of the sentence was created.
    - This representation can be used for:
        • Sentiment Analysis
        • Chatbots
        • Text Classification
        • Review Understanding
        • Recommendation Systems
    """)

    # ------------------------------------------------------
    # DOWNLOAD REPORT
    # ------------------------------------------------------

    csv = token_df.to_csv(index=False)

    st.download_button(
        "📥 Download Investigation Report",
        csv,
        file_name="language_analysis.csv",
        mime="text/csv"
    )

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🤖 About BERT")

st.sidebar.write("""
BERT stands for:

**Bidirectional Encoder Representations from Transformers**

It helps computers understand:
- Context
- Meaning
- Relationships between words

Applications:
- ChatGPT-like systems
- Search engines
- Translation
- Sentiment analysis
- Question answering
""")