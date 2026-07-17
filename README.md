# 📧 Spam Email Classifier

A machine learning project that classifies text messages as **Spam** or **Ham (Not Spam)** using the **Multinomial Naive Bayes** algorithm. The application preprocesses text, converts it into numerical features using **CountVectorizer**, trains a classification model, evaluates its performance, and allows users to classify their own messages from the command line.

## ✨ Features

* 📩 Detects whether a message is **Spam** or **Ham**
* 🧹 Text preprocessing (lowercase and whitespace cleanup)
* 🔤 Converts text into numerical features using **Bag-of-Words**
* 🤖 Trains a **Multinomial Naive Bayes** classifier
* 📊 Displays:

  * Model Accuracy
  * Confusion Matrix
  * Classification Report
* 💬 Allows users to enter custom messages for live prediction
* 📈 Shows prediction confidence for both Spam and Ham classes

## 🛠️ Technologies Used

* Python 3
* Pandas
* Scikit-learn
* CountVectorizer
* Multinomial Naive Bayes

## 📁 Project Structure

```text
spam-email-classifier/
│── classifier.py
│── spam_dataset.csv
│── README.md
└── requirements.txt
```

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Manoj1234-bot/spam-email-classifier.git
```

### 2. Navigate to the project

```bash
cd spam-email-classifier
```

### 3. Install the required libraries

```bash
pip install pandas scikit-learn
```

### 4. Run the project

```bash
python classifier.py
```

## ⚙️ How It Works

1. Loads the spam/ham dataset from a CSV file.
2. Cleans the text by converting it to lowercase and removing extra spaces.
3. Converts text into numerical features using **CountVectorizer**.
4. Splits the dataset into training and testing sets.
5. Trains a **Multinomial Naive Bayes** classifier.
6. Evaluates the model using accuracy, confusion matrix, and classification report.
7. Accepts user input and predicts whether the message is Spam or Ham, along with prediction confidence.

## 📊 Dataset

The project uses a CSV dataset containing:

* **label** (spam / ham)
* **text** (message content)

This sample dataset is suitable for learning and demonstration. It can be replaced with larger public datasets (such as the UCI SMS Spam Collection) without changing the core logic.

## 📚 What I Learned

* Learned how to preprocess text data, convert it into numerical features using **CountVectorizer**, and build a text classification model with the **Multinomial Naive Bayes** algorithm.
* Improved my understanding of machine learning workflows, dataset handling with Pandas, model evaluation, prediction confidence, and implementing a simple NLP-based spam detection system.

## 🚀 Future Improvements

* 🌐 Build a Flask web interface
* 📱 Create a responsive frontend
* 📧 Support email file uploads
* 🧠 Train on a larger real-world dataset
* 💾 Save and reload trained models using Joblib
* ☁️ Deploy the application online

## 👨‍💻 Author

**Manoj S**

---

⭐ If you found this project useful, consider giving it a **Star** on GitHub. Contributions and feedback are always welcome!
