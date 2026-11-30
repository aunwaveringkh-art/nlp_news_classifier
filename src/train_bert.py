import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from src.data_loader import load_data, preprocess_data, split_data, CATEGORIES

# ==========================================
# ГИПЕРПАРАМЕТРЫ ДЛЯ BERT
# ==========================================
MODEL_NAME = "cointegrated/rubert-tiny2"
MAX_LEN = 256
BATCH_SIZE = 32
EPOCHS = 5
LR = 2e-5

class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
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

def train():
    df = load_data()
    df = preprocess_data(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    
    print(f"[INFO] Загружаем токенизатор {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    train_ds = NewsDataset(X_train, y_train, tokenizer)
    val_ds = NewsDataset(X_val, y_val, tokenizer)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Устройство: {device}")
    
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(CATEGORIES)
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_f1 = 0
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].numpy()
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                
                val_preds.extend(preds)
                val_targets.extend(labels)
                
        val_f1 = f1_score(val_targets, val_preds, average='macro')
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Val Macro-F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            
            RESULTS_DIR = os.path.join(BASE_DIR, "results")
            BERT_DIR = os.path.join(RESULTS_DIR, "bert_model")
            os.makedirs(BERT_DIR, exist_ok=True)
            
            model.save_pretrained(BERT_DIR)
            tokenizer.save_pretrained(BERT_DIR)
            print(f"  --> Модель сохранена (Val F1: {best_f1:.4f})")
            
    print("[INFO] Обучение BERT завершено.")

if __name__ == "__main__":
    train()