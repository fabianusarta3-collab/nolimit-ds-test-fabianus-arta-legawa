import gradio as gr
import numpy as np
import re
import pickle
import faiss
import xgboost as xgb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

# LOAD DATASET
ds = load_dataset("AIbnuHibban/e-commerce-sentiment-bahasa-indonesia")
data = ds["train"].to_pandas()

texts = data["comment"].tolist()
labels = data["sentiment"].tolist()

# CLEAN TEXT
def clean_text(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


texts_clean = [clean_text(t) for t in texts]

# LOAD EMBEDDING MODEL
embed_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
)

# Generate embeddings
embeddings = embed_model.encode(texts_clean, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

# BUILD FAISS INDEX
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# 5. TRAIN CLASSIFIER
le = LabelEncoder()
y_enc = le.fit_transform(labels)

model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    eval_metric="mlogloss"
)

model.fit(embeddings, y_enc)

# 6. SENTIMENT PREDICTION
def predict_sentiment(text):
    text = clean_text(text)
    emb = embed_model.encode([text])
    pred = model.predict(emb)
    return le.inverse_transform(pred)[0]

# 7. SIMILARITY SEARCH
def search_similar(text, k=5):
    text = clean_text(text)
    query_emb = embed_model.encode([text])
    query_emb = np.array(query_emb).astype("float32")

    D, I = index.search(query_emb, k)

    results = []
    for idx in I[0]:
        results.append(texts[idx])

    return "\n\n".join(results)


# 8. GRADIO INTERFACE
import gradio as gr

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

* {
    font-family: 'Poppins', sans-serif !important;
}

body {
    background-color: #f5f7fb;
}

.gradio-container {
    max-width: 1000px !important;
    margin: auto;
}

.main-title {
    font-size: 64px !important;
    font-weight: 800 !important;
    letter-spacing: -1.5px;
    line-height: 1.1;
    text-align: center;
    margin-bottom: 10px;
    background: linear-gradient(90deg, #4f46e5, #6366f1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    font-size: 22px !important;
    font-weight: 400 !important;
    text-align: center;
    color: #6b7280;
    margin-bottom: 50px;
}


.card {
    background: white;
    padding: 28px;
    border-radius: 16px;
    box-shadow: 0 6px 30px rgba(0,0,0,0.06);
}

button {
    font-weight: 600 !important;
    font-size: 15px !important;
    letter-spacing: 0.3px;
}

textarea, input {
    font-size: 15px !important;
    font-weight: 400 !important;
}
"""

# ===============================
# INTERFACE
# ===============================
with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate"
    ),
    css=custom_css
) as demo:

    # HEADER
    gr.HTML("""
<h1 class="main-title">
E-Commerce Sentiment Analysis 🛍️
</h1>
<p class="subtitle">
Sentiment Prediction & Semantic Similarity Search
</p>
""")

    with gr.Tabs():

        # ==========================================
        # TAB 1 - SENTIMENT PREDICTION
        # ==========================================
        with gr.Tab("Sentiment Prediction"):

            with gr.Group(elem_classes="card"):

                with gr.Row():

                    # LEFT COLUMN
                    with gr.Column():
                        gr.Markdown("### Input Review")

                        input_text = gr.Textbox(
                            placeholder="Masukkan review e-commerce dalam Bahasa Indonesia...",
                            lines=5
                        )

                        btn_predict = gr.Button(
                            "Predict Sentiment",
                            variant="primary"
                        )

                    # RIGHT COLUMN
                    with gr.Column():
                        gr.Markdown("### Model Prediction")

                        output_sentiment = gr.Label(
                            label="Sentiment & Confidence"
                        )

                btn_predict.click(
                    predict_sentiment,
                    inputs=input_text,
                    outputs=output_sentiment,
                    show_progress=True
                )

        # ==========================================
        # TAB 2 - SIMILARITY SEARCH
        # ==========================================
        with gr.Tab("Similarity Search"):

            with gr.Group(elem_classes="card"):

                with gr.Row():

                    # LEFT COLUMN
                    with gr.Column():
                        gr.Markdown("### Search Query")

                        input_search = gr.Textbox(
                            placeholder="Masukkan teks untuk mencari review paling mirip...",
                            lines=5
                        )

                        btn_search = gr.Button(
                            "Search Similar Reviews",
                            variant="primary"
                        )

                    # RIGHT COLUMN
                    with gr.Column():
                        gr.Markdown("### Top Similar Reviews")

                        output_similar = gr.Textbox(
                            lines=12,
                            interactive=False
                        )

                btn_search.click(
                    search_similar,
                    inputs=input_search,
                    outputs=output_similar,
                    show_progress=True
                )

    # MODEL INFO
    gr.Markdown("""
    ---
    **Model Information**

    Sentiment Model: IndoBERT Fine-Tuned  
    Embedding Model: Sentence Transformer  
    Similarity Engine: FAISS  
    """)

demo.launch()