# Disaster Tweet Classification Project

This repository contains the full workflow for the **Kaggle NLP Disaster Tweets** classification challenge.  
The goal is to build machine learning and deep learning models that classify whether a tweet refers to a real disaster.

---

## 📌 Project Overview

This project explores three modeling approaches:

1. **TF–IDF + Logistic Regression (Baseline)**  
2. **SimpleRNN Model**  
3. **Bidirectional LSTM Model**

Each model was trained and evaluated using F1-score, the primary Kaggle metric.  
The final selected model (BiLSTM) provided the strongest performance.

---

## 📊 Key Results

| Model | Validation F1 |
|-------|---------------|
| TF–IDF + Logistic Regression | **0.760** |
| SimpleRNN | **0.660** |
| Bidirectional LSTM | **0.774** |

The BiLSTM performed best overall due to its ability to capture sequential context and long-range dependencies in tweets.

---

## 📁 Repository Structure

```
.
├── notebook.ipynb                # Main analysis notebook
├── submission_rnn_lstm.csv       # Final Kaggle submission
├── README.md                     # Project summary
└── (optional) models/            # Saved model weights (if added)
```

---

## 🧪 Methods

### **Text Processing**
- Lowercasing
- Removing URLs, mentions, hashtags, punctuation
- Tokenization and padding for deep learning models
- TF–IDF vectorization for the baseline model

### **Models**
- Logistic Regression on sparse TF–IDF vectors  
- SimpleRNN with learned embeddings  
- Bidirectional LSTM with dropout regularization

### **Evaluation**
- Train/validation split (80/20)
- F1-score for comparison
- Classification reports for detailed metrics

---

## 🚀 How to Run

1. Install required libraries:

```
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn
```

2. Open the notebook:

```
jupyter notebook notebook.ipynb
```

3. Train each model and generate predictions for Kaggle.

---

## 📤 Final Submission

The final submission file is generated using the Bidirectional LSTM model and saved as:

```
submission_rnn_lstm.csv
```

Upload this file to Kaggle to view your leaderboard score.

---

## 📚 References

- Kaggle Competition: https://www.kaggle.com/competitions/nlp-getting-started  
- TensorFlow Documentation: https://www.tensorflow.org  
- Scikit-learn Documentation: https://scikit-learn.org  

---

## ✔️ Conclusion

The BiLSTM model achieved the highest F1-score and was selected as the final model for submission.  
This project demonstrates how both traditional ML and deep learning methods can be applied to NLP tasks and compared systematically.

