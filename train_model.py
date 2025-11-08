import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ---------------------------
# 1️⃣ Dataset Creation
# ---------------------------
data = {
    "text": [
        "I love this movie, it’s amazing!",
        "This film was terrible, I hated it.",
        "What a fantastic experience!",
        "Awful plot and bad acting.",
        "It was okay, not too bad.",
        "Absolutely wonderful storytelling!",
        "Worst film I’ve ever seen.",
        "Super boring and long.",
        "Beautiful direction and acting.",
        "Mediocre at best."
    ],
    "label": [
        "positive",
        "negative",
        "positive",
        "negative",
        "neutral",
        "positive",
        "negative",
        "negative",
        "positive",
        "neutral"
    ]
}

df = pd.DataFrame(data)

# ---------------------------
# 2️⃣ Preprocessing
# ---------------------------
X = df["text"]
y = df["label"]

vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
X_vec = vectorizer.fit_transform(X)

# ---------------------------
# 3️⃣ Train/Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# ---------------------------
# 4️⃣ Model Training
# ---------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------
# 5️⃣ Evaluation
# ---------------------------
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------------------
# 6️⃣ Save Model + Vectorizer
# ---------------------------
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\n✅ Model and vectorizer saved successfully!")
