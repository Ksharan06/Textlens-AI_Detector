import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ── Replicate notebook pipeline exactly ───────────────────────────────────────

DATA_PATH = "advanced.csv"

print("Loading data...")
df = pd.read_csv(DATA_PATH)
df["label"] = df["label"].apply(lambda x: 0 if x == "human" else 1)

def add_features(df):
    df = df.copy()
    df["avg_word_len"]  = df["text"].apply(lambda x: sum(len(w) for w in x.split()) / (len(x.split()) + 1))
    df["punct_count"]   = df["text"].apply(lambda x: sum(1 for c in x if c in ",.?!;:"))
    df["upper_ratio"]   = df["text"].apply(lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1))
    return df

df = add_features(df)

X = df[["text", "word_count", "char_count", "avg_word_len", "punct_count", "upper_ratio"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

text_features = FeatureUnion([
    ('word_tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
    ('char_tfidf', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=2000))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('text', text_features, 'text'),
        ('num', StandardScaler(), ['word_count', 'char_count', 'avg_word_len', 'punct_count', 'upper_ratio'])
    ]
)

print("Training model...")
X_train_t = preprocessor.fit_transform(X_train)
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_t, y_train)
print("Model ready.")

# ── Flask API ─────────────────────────────────────────────────────────────────

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)
CORS(app)   # allow the frontend (file:// or localhost) to call this

@app.route("/")
def home():
    return render_template("index.html")

def build_input_df(text: str) -> pd.DataFrame:
    """Turn raw text into the same feature DataFrame the model expects."""
    words      = text.split()
    word_count = len(words)
    char_count = len(text)
    avg_word_len  = sum(len(w) for w in words) / (word_count + 1) if word_count else 1
    punct_count   = sum(1 for c in text if c in ",.?!;:")
    upper_ratio   = sum(1 for c in text if c.isupper()) / (len(text) + 1) if text else 1

    return pd.DataFrame([{
        "text":         text,
        "word_count":   word_count,
        "char_count":   char_count,
        "avg_word_len": avg_word_len,
        "punct_count":  punct_count,
        "upper_ratio":  upper_ratio,
    }])

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    input_df   = build_input_df(text)
    input_t    = preprocessor.transform(input_df)
    prob       = float(model.predict_proba(input_t)[0][1])

    return jsonify({"ai_probability": prob})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
