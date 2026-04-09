import pandas as pd
import numpy as np
import re
import os
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.pipeline import Pipeline
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

class SMSModel:
    def __init__(self):
        self.pipeline = None
        self.label_names = ['Ham', 'Spam']
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))

    def preprocess(self, text):
        text = str(text).lower()
        text = re.sub(r'[^a-z\s]', '', text)
        tokens = text.split()
        tokens = [self.stemmer.stem(w) for w in tokens if w not in self.stop_words]
        return ' '.join(tokens)

    def load_data(self):
        dataset_path = os.path.join(os.path.dirname(__file__), 'datasets', 'spam.csv')
        
        # Try different encodings
        for enc in ['latin-1', 'utf-8', 'cp1252']:
            try:
                df = pd.read_csv(dataset_path, encoding=enc)
                break
            except:
                continue

        print(f"[SMS] Columns found: {list(df.columns)}")
        print(f"[SMS] Shape: {df.shape}")

        # Normalize column names - handle any format
        df.columns = [str(c).strip().lower() for c in df.columns]

        # Find label column
        label_col = None
        for candidate in ['v1', 'label', 'class', 'category', 'type', 'target']:
            if candidate in df.columns:
                label_col = candidate
                break
        if label_col is None:
            label_col = df.columns[0]  # first column

        # Find text column
        text_col = None
        for candidate in ['v2', 'message', 'text', 'sms', 'content', 'msg']:
            if candidate in df.columns:
                text_col = candidate
                break
        if text_col is None:
            text_col = df.columns[1]  # second column

        print(f"[SMS] Using label='{label_col}', text='{text_col}'")

        df = df[[label_col, text_col]].dropna()
        df.columns = ['label', 'message']

        # Normalize labels - handle spam/ham in any case
        df['label'] = df['label'].str.strip().str.lower()
        print(f"[SMS] Unique labels: {df['label'].unique()}")
        
        df['label_num'] = (df['label'] == 'spam').astype(int)
        return df

    def train(self):
        df = self.load_data()
        df['clean'] = df['message'].apply(self.preprocess)

        X = df['clean']
        y = df['label_num']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000)),
            ('nb', MultinomialNB())
        ])
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_test)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.pipeline, X, y, cv=skf, scoring='accuracy')

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Error analysis
        test_df = pd.DataFrame({
            'message': X_test.values,
            'actual': y_test.values,
            'predicted': y_pred
        })
        errors = test_df[test_df['actual'] != test_df['predicted']].head(10)
        error_analysis = []
        for _, row in errors.iterrows():
            error_analysis.append({
                'text': str(row['message'])[:120],
                'actual': self.label_names[int(row['actual'])],
                'predicted': self.label_names[int(row['predicted'])]
            })

        class_dist = df['label'].value_counts().to_dict()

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
            'labels': ['Ham', 'Spam'],
            'error_analysis': error_analysis,
            'class_distribution': class_dist
        }

    def predict(self, text):
        if self.pipeline is None:
            return {'error': 'Model not trained yet. Please train first.'}
        clean = self.preprocess(text)
        prediction = int(self.pipeline.predict([clean])[0])
        proba = self.pipeline.predict_proba([clean])[0]
        return {
            'prediction': self.label_names[prediction],
            'label': 'spam' if prediction == 1 else 'ham',
            'confidence': round(float(max(proba)) * 100, 2),
            'probabilities': {
                'Ham': round(float(proba[0]) * 100, 2),
                'Spam': round(float(proba[1]) * 100, 2)
            }
        }
