# 📰 Fake News Detection using Machine Learning

### Project 7 — AI-Based Fake News Classifier

A machine learning project that classifies news articles as **REAL** or **FAKE** using Natural Language Processing (NLP) and machine learning.

The project uses **TF-IDF Vectorization** with two classification models:

* Passive Aggressive Classifier
* Logistic Regression

The model with the better accuracy is automatically selected and saved for use in a web application.

---

## 🚀 Features

* 📰 Fake vs Real news classification
* 🧹 Text cleaning and preprocessing
* 🔤 TF-IDF text vectorization
* 🤖 Passive Aggressive Classifier
* 📊 Logistic Regression
* 📈 Accuracy comparison
* 🔲 Confusion matrix
* 📋 Classification report
* 💾 Save trained model as `model.pkl`
* 💾 Save TF-IDF vectorizer as `vectorizer.pkl`
* 🌐 Can be connected to a newspaper-style web application
* ✍️ Test your own news headline or article

---

## 🧠 Machine Learning Pipeline

```text
News Article
     ↓
Text Cleaning
     ↓
TF-IDF Vectorization
     ↓
Train/Test Split
     ↓
 ┌─────────────────────────┐
 │                         │
 ▼                         ▼
Passive Aggressive     Logistic Regression
Classifier
 │                         │
 └───────────┬─────────────┘
             ↓
      Compare Accuracy
             ↓
        Best Model
             ↓
       REAL / FAKE
```

---

## 📂 Project Structure

```text
Fake-News-Detection/
│
├── Fake_News_Detection.ipynb
├── Fake.csv
├── True.csv
├── model.pkl
├── vectorizer.pkl
├── app.py
├── README.md
└── requirements.txt
```

> `Fake.csv` and `True.csv` are the datasets used for training.

---

## 📊 Dataset

This project is designed to work with the **Fake and Real News Dataset** available on Kaggle.

Dataset:

**Fake and Real News Dataset — Clément Bisaillon**

https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Download:

```text
Fake.csv
True.csv
```

and place both files in the same folder as the notebook.

### Dataset Labels

| Dataset    | Label |
| ---------- | ----- |
| `Fake.csv` | FAKE  |
| `True.csv` | REAL  |

The notebook combines the `title` and `text` columns to create the input used by the machine learning model.

---

## 🧹 Text Preprocessing

The project cleans the news text before training.

The preprocessing includes:

* Converting text to lowercase
* Removing URLs
* Removing HTML tags
* Removing punctuation
* Removing numbers
* Removing extra whitespace

Example:

```text
"BREAKING!!! Scientists discovered something amazing: https://example.com"

                ↓

"breaking scientists discovered something amazing"
```

---

## 🔤 TF-IDF Vectorization

The cleaned news articles are converted into numerical features using:

```python
TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    min_df=2
)
```

TF-IDF allows the machine learning algorithms to work with text data by representing words as numerical features.

---

## 🤖 Machine Learning Models

### 1. Passive Aggressive Classifier

The first model used is the Passive Aggressive Classifier.

```python
PassiveAggressiveClassifier(
    max_iter=100,
    random_state=42
)
```

Its accuracy is calculated using the test dataset.

### 2. Logistic Regression

The second model is Logistic Regression.

```python
LogisticRegression(max_iter=1000)
```

The notebook compares both models and automatically selects the model with the higher test accuracy.

---

## 🏆 Model Selection

The best-performing model is automatically selected:

```python
best_model, best_name = (
    (logreg, "Logistic Regression")
    if logreg_acc >= pac_acc
    else (pac, "Passive Aggressive Classifier")
)
```

The selected model is then used for final predictions.

---

## 📈 Model Evaluation

The project evaluates the selected model using:

### Accuracy

Measures how many predictions were correct.

### Classification Report

Provides:

* Precision
* Recall
* F1-score
* Support

### Confusion Matrix

The confusion matrix shows the number of:

* Correct REAL predictions
* Correct FAKE predictions
* Incorrect REAL predictions
* Incorrect FAKE predictions

---

## 💾 Saved Model

After training, two files are created:

```text
model.pkl
vectorizer.pkl
```

### `model.pkl`

Contains the trained machine learning model.

### `vectorizer.pkl`

Contains the trained TF-IDF vectorizer.

These files allow the trained model to be reused without training it every time.

---

## 🌐 Web Application

The trained model can be connected to a browser-based web application.

The application can use:

```text
app.py
model.pkl
vectorizer.pkl
```

to provide live fake-news predictions.

Example workflow:

```text
User enters news
       ↓
Web Application
       ↓
Text Cleaning
       ↓
TF-IDF Vectorizer
       ↓
Trained Model
       ↓
Prediction
       ↓
🟢 REAL / 🔴 FAKE
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Fake-News-Detection.git
```

Enter the project directory:

```bash
cd Fake-News-Detection
```

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## ▶️ Running the Notebook

Open the notebook using Jupyter:

```bash
jupyter notebook
```

Then open:

```text
Fake_News_Detection.ipynb
```

Run the cells from top to bottom.

---

## ▶️ Running the Web Application

After generating:

```text
model.pkl
vectorizer.pkl
```

run:

```bash
python app.py
```

Then open the local address shown by the application in your browser.

---

## 🧪 Example

Input:

```text
Scientists confirm a new miracle pill cures every disease overnight, doctors are shocked!
```

The model processes the text and returns a prediction such as:

```text
Prediction: FAKE
```

For models that support probability scores, the application can also display a confidence value.

---

## ⚠️ Important Note

This project is a **machine learning prediction system**, not a guaranteed fact-checking system.

A prediction of `REAL` does not prove that a news article is factually true, and a prediction of `FAKE` does not independently prove that it is false.

The model's performance depends heavily on the quality and representativeness of the training dataset.

For production-quality results, use a sufficiently large and reliable dataset and evaluate the model on appropriate unseen data.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Natural Language Processing (NLP)
* TF-IDF
* Machine Learning
* Jupyter Notebook
* Pickle

---

## 📌 Project Objective

The main objective of this project is to demonstrate how **Machine Learning and Natural Language Processing can be used to classify news articles as REAL or FAKE**.

The project also demonstrates the complete machine learning workflow:

```text
Dataset
   ↓
Data Cleaning
   ↓
Preprocessing
   ↓
Feature Extraction
   ↓
Model Training
   ↓
Model Comparison
   ↓
Evaluation
   ↓
Model Saving
   ↓
Web Application
```

---

## 👨‍💻 Author

**Shivam Kumar**
### By The Help of Ai

### Fake News Detection — Project 7

Built as an educational machine learning project demonstrating text classification and NLP.

---

## ⭐ If You Like This Project

If you find this project useful, consider giving the repository a ⭐ on GitHub.
