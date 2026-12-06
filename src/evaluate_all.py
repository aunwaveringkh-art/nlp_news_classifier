import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                             average_precision_score, confusion_matrix, classification_report)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset

# --- ИСПРАВЛЕНИЕ ПУТЕЙ ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
sys.path.append(BASE_DIR)

from src.data_loader import load_data, preprocess_data, split_data, CATEGORIES
from src.train_rnn import Vocab, NewsDataset as RnnDataset, BiLSTMClassifier

# --- КЛАСС DATASET ДЛЯ BERT (исправляет ошибку) ---
class BertDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def get_predictions_classic(X_test):
    from final.classic import MODELS, features, scores
    vectors, base, expert = joblib.load(MODELS/'classic.joblib')
    ranks = scores(base, expert, features(vectors, X_test), hybrid=False)
    return ranks.argmax(axis=1), ranks

def compute_metrics(y_true, y_pred, y_prob=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average='macro'),
        "weighted_f1": f1_score(y_true, y_pred, average='weighted'),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc_ovr"] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
            from sklearn.preprocessing import label_binarize
            from sklearn.metrics import precision_recall_curve, auc
            binary = label_binarize(y_true, classes=np.arange(y_prob.shape[1]))
            metrics["average_precision_macro"] = average_precision_score(binary,y_prob)
            areas=[]
            for k in range(y_prob.shape[1]):
                precision,recall,_=precision_recall_curve(binary[:,k],y_prob[:,k])
                areas.append(auc(recall,precision))
            metrics["pr_auc_ovr"] = float(np.mean(areas))
        except ValueError:
            metrics["roc_auc_ovr"] = None
            metrics["pr_auc_ovr"] = None
    return metrics

def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CATEGORIES.values(), yticklabels=CATEGORIES.values())
    plt.title(title)
    plt.ylabel('Истинный класс')
    plt.xlabel('Предсказанный класс')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename))
    plt.close()
    print(f"[INFO] Матрица ошибок сохранена: {filename}")

def evaluate():
    df = load_data()
    df = preprocess_data(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    y_test = np.array(y_test)
    
    test_lengths = np.array([len(t.split()) for t in X_test])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = {}

    # 1. КЛАССИКА (SVM)
    classic_preds, classic_scores = get_predictions_classic(X_test)
    classic_metrics = compute_metrics(y_test, classic_preds, classic_scores)
    all_results["Classic (SVM)"] = classic_metrics
    plot_confusion_matrix(y_test, classic_preds, "Confusion Matrix - Classic SVM", "cm_classic.png")

    # 2. RNN (Bi-LSTM)
    with open(os.path.join(RESULTS_DIR, "rnn_vocab.json"), "r", encoding="utf-8") as f:
        vocab_dict = json.load(f)
    
    vocab = Vocab([])
    vocab.word2idx = vocab_dict
    
    rnn_ds = RnnDataset(X_test, y_test, vocab)
    rnn_loader = DataLoader(rnn_ds, batch_size=64)
    
    rnn_model = BiLSTMClassifier(vocab_size=len(vocab)).to(device)
    rnn_model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, "rnn_bilstm_model.pth"), map_location=device))
    rnn_model.eval()
    
    rnn_preds, rnn_probs = [], []
    with torch.no_grad():
        for texts, _ in rnn_loader:
            texts = texts.to(device)
            outputs = rnn_model(texts)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            rnn_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            rnn_probs.extend(probs)
            
    rnn_probs = np.array(rnn_probs)
    rnn_metrics = compute_metrics(y_test, rnn_preds, rnn_probs)
    all_results["RNN (Bi-LSTM)"] = rnn_metrics
    plot_confusion_matrix(y_test, rnn_preds, "Confusion Matrix - RNN Bi-LSTM", "cm_rnn.png")

    # 3. BERT
    bert_tokenizer = AutoTokenizer.from_pretrained(os.path.join(RESULTS_DIR, "bert_model"))
    bert_model = AutoModelForSequenceClassification.from_pretrained(os.path.join(RESULTS_DIR, "bert_model")).to(device)
    bert_model.eval()
    
    # ИСПОЛЬЗУЕМ НОВЫЙ DATASET
    bert_ds = BertDataset(X_test, y_test, bert_tokenizer) 
    bert_loader = DataLoader(bert_ds, batch_size=32)
    
    bert_preds, bert_probs = [], []
    with torch.no_grad():
        for batch in bert_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()
            bert_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            bert_probs.extend(probs)
            
    bert_probs = np.array(bert_probs)
    bert_metrics = compute_metrics(y_test, bert_preds, bert_probs)
    all_results["BERT"] = bert_metrics
    plot_confusion_matrix(y_test, bert_preds, "Confusion Matrix - BERT", "cm_bert.png")

    # ИТОГИ
    print("\n" + "="*50)
    print("ИТОГОВЫЕ МЕТРИКИ НА TEST:")
    print("="*50)
    print(pd.DataFrame(all_results).T.to_string())
    
    with open(os.path.join(RESULTS_DIR, "all_models_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)

    # Анализ ошибок
    bert_preds = np.array(bert_preds)
    errors = bert_preds != y_test
    
    plt.figure(figsize=(10, 5))
    sns.boxplot(x=errors, y=test_lengths)
    plt.xticks([0, 1], ['Правильно', 'Ошибка'])
    plt.title('Зависимость ошибок BERT от длины текста')
    plt.xlabel('Предсказание')
    plt.ylabel('Количество слов в тексте')
    plt.savefig(os.path.join(RESULTS_DIR, 'error_analysis_length.png'))
    plt.close()
    
    print(f"\n[INFO] Средняя длина правильных: {np.mean(test_lengths[~errors]):.1f} слов")
    print(f"[INFO] Средняя длина ошибок: {np.mean(test_lengths[errors]):.1f} слов")
    print("[INFO] Вся аналитика сохранена в папке results/")

if __name__ == "__main__":
    evaluate()