"""
Day 7 - Spam Email Classifier
Core Skills: Naive Bayes, text preprocessing (scikit-learn)
Author: Manoj S

Approach:
- Load a small labeled dataset of spam/ham (not spam) messages.
- Convert text into numeric features using CountVectorizer (bag-of-words).
- Train a Multinomial Naive Bayes classifier - the standard, fast baseline
  algorithm for text classification tasks like spam detection.
- Evaluate accuracy on a held-out test set.
- Let the user type their own message and get a live prediction.

NOTE ON THE DATASET:
The bundled `spam_dataset.csv` is a small illustrative dataset (60 messages)
for demo/learning purposes - it is NOT a scraped real-world email database.
For a stronger, more realistic model, swap in a public dataset such as the
UCI "SMS Spam Collection" (5,574 real labeled messages), which works with
this exact same script - just replace the CSV and keep the same column
names (label, text).
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def load_data(csv_path="spam_dataset.csv"):
    """Load the labeled spam/ham dataset."""
    df = pd.read_csv(csv_path)
    return df


def preprocess_text(text):
    """Basic cleanup: lowercase and strip extra whitespace."""
    return text.lower().strip()


def train_model(df):
    """
    Vectorize the text with CountVectorizer (bag-of-words), split into
    train/test sets, and train a Multinomial Naive Bayes classifier.
    """
    df["clean_text"] = df["text"].apply(preprocess_text)

    X = df["clean_text"]
    y = df["label"]

    # Convert text into a matrix of word counts
    vectorizer = CountVectorizer(stop_words="english")
    X_vectorized = vectorizer.fit_transform(X)

    # 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized, y, test_size=0.2, random_state=42, stratify=y
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Evaluate on the held-out test set
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nModel trained on {len(X_train.toarray())} messages, tested on {len(X_test.toarray())} messages.")
    print(f"Test Accuracy: {accuracy * 100:.2f}%\n")
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return model, vectorizer


def predict_message(model, vectorizer, message):
    """Predict whether a single message is spam or ham, with confidence."""
    clean = preprocess_text(message)
    vectorized = vectorizer.transform([clean])

    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]

    classes = model.classes_
    prob_dict = dict(zip(classes, probabilities))

    return prediction, prob_dict


def main():
    print("=" * 55)
    print("        📧  SPAM EMAIL CLASSIFIER (Naive Bayes)")
    print("=" * 55)

    df = load_data()
    model, vectorizer = train_model(df)

    print("-" * 55)
    print("Try it yourself! Type a message to classify (or 'quit' to exit)")
    print("-" * 55)

    while True:
        user_input = input("\nEnter a message: ").strip()

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if not user_input:
            print("Please enter some text.")
            continue

        prediction, probs = predict_message(model, vectorizer, user_input)

        label_display = "🚫 SPAM" if prediction == "spam" else "✅ HAM (Not Spam)"
        print(f"\nPrediction: {label_display}")
        print(f"Confidence -> Spam: {probs['spam']*100:.1f}%  |  Ham: {probs['ham']*100:.1f}%")


if __name__ == "__main__":
    main()