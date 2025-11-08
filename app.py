from flask import Flask, render_template, request
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import joblib

app = Flask(__name__)

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

vader = SentimentIntensityAnalyzer()

@app.route("/", methods=["GET", "POST"])
def home():
    user_input = ""
    vader_sentiment = ""
    vader_score = ""
    ml_sentiment = ""


    if request.method == "POST":
        user_input = request.form["text"]

        vader_result = vader.polarity_scores(user_input)
        compound = vader_result["compound"]

        if compound >= 0.05:
            vader_sentiment = "Postive"
        elif compound <= -0.05:
            vader_sentiment = "Negative"
        else:
            vader_sentiment = "Neutral"

        vader_score = round(compound, 2)

        input_vec = vectorizer.transform([user_input])
        ml_pred = model.predict(input_vec)[0]
        ml_sentiment = f"{ml_pred.capitalize()}"

    return render_template(
        "index.html",
        user_input = user_input,
        vader_sentiment = vader_sentiment,
        vader_score = vader_score,
        ml_sentiment = ml_sentiment,
    )

if __name__ == "__main__":
    app.run(debug=True)