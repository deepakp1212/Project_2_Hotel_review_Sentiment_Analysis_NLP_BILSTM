# 🧠 Hotel Reviews Sentiment Analysis using RNN, LSTM, BiLSTM

This project performs **sentiment analysis** on hotel reviews using deep learning models including **Simple RNN, LSTM, and Bi-LSTM**. The aim is to classify reviews into **positive** or **negative** sentiments.

---

## 📁 Project Structure

- `NLP_practical1_Sentiment_analysis.ipynb` — Jupyter notebook with full model pipeline
- `README.md` — Project overview
- `requirements.txt` — Dependencies (optional)
- Dataset — Pulled from Kaggle or similar source

---

## 🧾 Dataset

- Dataset: Hotel Reviews (Text + Labels)
- Features: `review.text`, `label` (0 = negative, 1 = positive)
- Source: [Kaggle Dataset Link Here](#) *(insert link)*

---

## 🧹 Data Preprocessing

- Lowercasing, punctuation removal
- Tokenization and stopword removal using `nltk`
- Text to sequence conversion using `Tokenizer`
- Padding sequences for uniform input length

---

## 🧠 Models Used

| Model     | Architecture                                 |
|-----------|----------------------------------------------|
| RNN       | Embedding → SimpleRNN → Dense                |
| LSTM      | Embedding → LSTM → Dense                     |
| BiLSTM    | Embedding → Bidirectional(LSTM) → Dense      |

---

## 📊 Performance Comparison

| Model     | Accuracy | Precision | Recall | F1-score |
|-----------|----------|-----------|--------|----------|
| RNN       | 0.81     | 0.83      | 0.81   | 0.76     |
| LSTM      | 0.90     | 0.90      | 0.90   | 0.90     |
| BiLSTM    | 0.89     | 0.89      | 0.89   | 0.89     |

*(Update values as per your final run)*

---

## ✅ Key Highlights

- Implemented RNN, LSTM, BiLSTM with `Keras`
- Preprocessing done with `nltk` and `re`
- Evaluated using classification report (Precision, Recall, F1)
- Trained on `Google Colab` using GPU

---

## 📌 Requirements

```bash
pip install tensorflow nltk pandas numpy scikit-learn matplotlib
