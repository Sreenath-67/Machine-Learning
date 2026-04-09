# NaiveSense — Naïve Bayes Text Classifier
## ML Project: SMS Spam + BBC News Classification

---

## 📁 Project Structure

```
naive_bayes_project/
├── backend/
│   ├── app.py              ← Flask API server
│   ├── sms_model.py        ← SMS Naïve Bayes model
│   ├── news_model.py       ← BBC News Naïve Bayes model
│   ├── requirements.txt    ← Python dependencies
│   └── datasets/
│       ├── spam.csv        ← SMS spam dataset (you add this)
│       └── bbc_news.csv    ← BBC news dataset (you add this)
│           OR
│       └── bbc/            ← OR BBC folder structure
│           ├── business/
│           ├── sport/
│           ├── tech/
│           ├── entertainment/
│           └── politics/
└── frontend/
    └── index.html          ← Full interactive UI
```

---

## ⬇️ Step 1: Download Datasets

### SMS Spam Dataset
1. Go to: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
2. Download → Extract → find `spam.csv`
3. Place it at: `backend/datasets/spam.csv`
   - Must have columns: `v1` (label: ham/spam) and `v2` (message)

### BBC News Dataset
**Option A — CSV format (easier):**
1. Go to: https://www.kaggle.com/competitions/learn-ai-bbc
   OR: https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification
2. Download → find `bbc_news.csv`
3. Place it at: `backend/datasets/bbc_news.csv`
   - Must have columns: `category` and `text` (or `content`)

**Option B — Raw BBC Folder:**
1. Download: http://mlg.ucd.ie/datasets/bbc.html
2. Extract to: `backend/datasets/bbc/`
   - Will auto-detect folders: business, sport, tech, entertainment, politics

---

## ⚙️ Step 2: Install Python Dependencies

Open Terminal / Command Prompt and run:

```bash
cd naive_bayes_project/backend
pip install flask flask-cors scikit-learn pandas numpy nltk
```

---

## ▶️ Step 3: Run the Backend (Flask Server)

```bash
cd naive_bayes_project/backend
python app.py
```

You should see:
```
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

⚠️ Keep this terminal open while using the app!

---

## 🌐 Step 4: Open the Frontend

Simply double-click `frontend/index.html` to open it in your browser.
OR right-click → Open With → Chrome/Edge/Firefox.

No web server needed for the frontend!

---

## 🎯 How to Use the App

1. **Choose a dataset** — Click SMS Spam or BBC News card
2. **Click "ANALYZE DATASET"** — Backend trains the model (takes ~5-15 seconds)
3. **View Results:**
   - Dataset overview (total, train/test size)
   - 80/20 split visualization
   - 5-Fold Stratified K-Fold cross-validation scores
   - Confusion matrix heatmap
   - Accuracy, Precision, Recall, F1 Score with ring charts
   - Error analysis (misclassified samples)
   - Charts: Class distribution, CV fold scores, metrics bar
4. **Real-Time Prediction:**
   - SMS: Type any message → Get SPAM or HAM classification
   - BBC News: Paste any news text → Get category prediction

---

## 🧠 Algorithm Details

| Property | Value |
|---|---|
| Algorithm | Multinomial Naïve Bayes |
| Feature Extraction | TF-IDF Vectorizer |
| SMS Features | 5,000 max features |
| News Features | 8,000 max features + bigrams |
| Cross Validation | 5-Fold Stratified K-Fold |
| Train/Test Split | 80% / 20% |
| Random State | 42 (reproducible) |
| Text Preprocessing | Lowercase, remove punctuation, stopword removal, Porter stemming |

### Why Naïve Bayes for Text?
- Assumes word features are conditionally independent given the class
- Works very well with TF-IDF features
- Fast training, even on large datasets
- Probabilistic output (gives confidence scores)

---

## 📊 Expected Results

| Dataset | Expected Accuracy |
|---|---|
| SMS Spam | ~97–99% |
| BBC News | ~95–98% |

---

## ❗ Troubleshooting

**"Failed to fetch" error in browser:**
- Make sure Flask is running: `python app.py`
- Check the terminal for errors
- Try opening http://127.0.0.1:5000 in browser — should show 404 (means server is running)

**Dataset not found error:**
- Double check file names and locations match exactly

**NLTK error:**
- Run in Python: `import nltk; nltk.download('stopwords')`
