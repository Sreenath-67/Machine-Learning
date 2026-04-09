import pandas as pd
import numpy as np
import re
import os
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

class NewsModel:
    def __init__(self):
        self.pipeline = None
        self.le = LabelEncoder()
        self.label_names = []
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))

    def preprocess(self, text):
        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        tokens = text.split()
        tokens = [self.stemmer.stem(w) for w in tokens if w not in self.stop_words and len(w) > 2]
        return ' '.join(tokens)

    def load_bbc_data(self):
        dataset_path = os.path.join(os.path.dirname(__file__), 'datasets', 'bbc_news.csv')

        # Try folder-based BBC dataset first
        bbc_folder = os.path.join(os.path.dirname(__file__), 'datasets', 'bbc')

        if os.path.exists(dataset_path):
            # Try different encodings
            for enc in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    df = pd.read_csv(dataset_path, encoding=enc)
                    break
                except:
                    continue

            print(f"[NEWS] Columns found: {list(df.columns)}")
            print(f"[NEWS] Shape: {df.shape}")

            # Normalize column names
            df.columns = [str(c).strip().lower() for c in df.columns]

            # Find category column
            cat_col = None
            for candidate in ['category', 'label', 'class', 'type', 'target', 'news_type']:
                if candidate in df.columns:
                    cat_col = candidate
                    break
            if cat_col is None:
                cat_col = df.columns[0]

            # Find text column
            text_col = None
            for candidate in ['text', 'content', 'article', 'body', 'description', 'news', 'story']:
                if candidate in df.columns:
                    text_col = candidate
                    break
            if text_col is None:
                # Pick the column with longest average text
                str_cols = [c for c in df.columns if c != cat_col]
                text_col = max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())

            print(f"[NEWS] Using category='{cat_col}', text='{text_col}'")

            df = df[[cat_col, text_col]].dropna()
            df.columns = ['category', 'text']
            df['category'] = df['category'].str.strip().str.lower()
            print(f"[NEWS] Unique categories: {df['category'].unique()}")
            return df

        elif os.path.exists(bbc_folder):
            records = []
            for category in os.listdir(bbc_folder):
                cat_path = os.path.join(bbc_folder, category)
                if os.path.isdir(cat_path):
                    for fname in os.listdir(cat_path):
                        if fname.endswith('.txt'):
                            try:
                                with open(os.path.join(cat_path, fname), 'r', encoding='utf-8', errors='ignore') as f:
                                    records.append({'category': category.lower(), 'text': f.read()})
                            except:
                                pass
            df = pd.DataFrame(records)
            print(f"[NEWS] Loaded {len(df)} articles from folder")
            print(f"[NEWS] Categories: {df['category'].unique()}")
            return df

        else:
            raise FileNotFoundError(
                "BBC dataset not found!\n"
                "Place 'bbc_news.csv' inside backend/datasets/\n"
                "OR extract BBC folder to backend/datasets/bbc/"
            )

    def train(self):
        df = self.load_bbc_data()
        df['clean'] = df['text'].apply(self.preprocess)

        y_encoded = self.le.fit_transform(df['category'])
        self.label_names = list(self.le.classes_)
        print(f"[NEWS] Label names: {self.label_names}")

        X = df['clean']
        y = y_encoded

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
            ('nb', MultinomialNB(alpha=0.1))
        ])
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_test)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.pipeline, X, y, cv=skf, scoring='accuracy')

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Per-class metrics
        report = classification_report(y_test, y_pred, target_names=self.label_names, output_dict=True, zero_division=0)
        per_class = {}
        for lname in self.label_names:
            if lname in report:
                per_class[lname] = {
                    'precision': round(float(report[lname]['precision']), 4),
                    'recall': round(float(report[lname]['recall']), 4),
                    'f1': round(float(report[lname]['f1-score']), 4),
                    'support': int(report[lname]['support'])
                }

        # Error analysis - safe version
        X_test_list = X_test.tolist()
        y_test_list = y_test.tolist()
        y_pred_list = y_pred.tolist()
        original_texts = df['text'].iloc[X_test.index].tolist()

        error_analysis = []
        for i in range(len(y_test_list)):
            if y_test_list[i] != y_pred_list[i]:
                error_analysis.append({
                    'text': str(original_texts[i])[:120],
                    'actual': self.label_names[int(y_test_list[i])],
                    'predicted': self.label_names[int(y_pred_list[i])]
                })
                if len(error_analysis) >= 10:
                    break

        class_dist = df['category'].value_counts().to_dict()

        return {
            'status': 'success',
            'split': {'train': 80, 'test': 20},
            'train_size': int(len(X_train)),
            'test_size': int(len(X_test)),
            'total_size': int(len(df)),
            'cross_validation': {
                'technique': '5-Fold Stratified K-Fold',
                'folds': 5,
                'scores': [round(float(s), 4) for s in cv_scores.tolist()],
                'mean': round(float(cv_scores.mean()), 4),
                'std': round(float(cv_scores.std()), 4)
            },
            'metrics': {
                'accuracy': round(float(acc), 4),
                'precision': round(float(prec), 4),
                'recall': round(float(rec), 4),
                'f1_score': round(float(f1), 4)
            },
            'confusion_matrix': cm,
            'labels': self.label_names,
            'per_class_metrics': per_class,
            'error_analysis': error_analysis,
            'class_distribution': class_dist
        }

    def predict(self, text):
        if self.pipeline is None:
            return {'error': 'Model not trained yet. Please train first.'}
        clean = self.preprocess(text)
        prediction = int(self.pipeline.predict([clean])[0])
        proba = self.pipeline.predict_proba([clean])[0]
        sorted_probs = sorted(
            zip(self.label_names, [round(float(p) * 100, 2) for p in proba]),
            key=lambda x: x[1], reverse=True
        )
        return {
            'prediction': self.label_names[prediction],
            'confidence': round(float(max(proba)) * 100, 2),
            'probabilities': dict(sorted_probs)
        }
