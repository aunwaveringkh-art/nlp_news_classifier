import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.metrics import f1_score
from tqdm import tqdm

# Импортируем твои функции загрузки
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from src.data_loader import load_data, preprocess_data, split_data, CATEGORIES

# ==========================================
# ГИПЕРПАРАМЕТРЫ
# ==========================================
EPOCHS = 15
PATIENCE = 3
BATCH_SIZE = 64
MAX_LEN = 256
EMBED_DIM = 128
HIDDEN_DIM = 128
LR = 1e-3
MAX_VOCAB = 30000
MIN_FREQ = 2

class Vocab:
    def __init__(self, texts, max_size=MAX_VOCAB, min_freq=MIN_FREQ):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        counter = Counter()
        for text in texts:
            counter.update(text.split())
        for word, freq in counter.most_common(max_size):
            if freq >= min_freq:
                self.word2idx[word] = len(self.word2idx)
                
    def __len__(self):
        return len(self.word2idx)
    
    def encode(self, text, max_len=MAX_LEN):
        tokens = text.split()
        ids = [self.word2idx.get(w, 1) for w in tokens] # 1 = <UNK>
        if len(ids) < max_len:
            ids += [0] * (max_len - len(ids)) # 0 = <PAD>
        else:
            ids = ids[:max_len]
        return ids

class NewsDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        ids = self.vocab.encode(self.texts[idx], self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, num_classes=len(CATEGORIES)):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        out = self.dropout(hidden)
        return self.fc(out)

def train():
    df = load_data()
    df = preprocess_data(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    
    vocab = Vocab(X_train)
    print(f"[INFO] Размер словаря: {len(vocab)}")
    
    train_ds = NewsDataset(X_train, y_train, vocab)
    val_ds = NewsDataset(X_val, y_val, vocab)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Устройство: {device}")
    
    model = BiLSTMClassifier(vocab_size=len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    best_f1 = 0
    epochs_no_improve = 0
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for texts, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            texts, labels = texts.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for texts, labels in val_loader:
                texts = texts.to(device)
                outputs = model(texts)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(labels.numpy())
                
        val_f1 = f1_score(val_targets, val_preds, average='macro')
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Val Macro-F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_no_improve = 0
            
            RESULTS_DIR = os.path.join(BASE_DIR, "results")
            os.makedirs(RESULTS_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "rnn_bilstm_model.pth"))
            with open(os.path.join(RESULTS_DIR, "rnn_vocab.json"), "w", encoding="utf-8") as f:
                json.dump(vocab.word2idx, f, ensure_ascii=False)
                
            print(f"  --> Модель сохранена (Val F1: {best_f1:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  --> Нет улучшения ({epochs_no_improve}/{PATIENCE})")
            if epochs_no_improve >= PATIENCE:
                print(f"[INFO] Early stopping на эпохе {epoch+1}. Лучший F1: {best_f1:.4f}")
                break
    
    print("[INFO] Обучение RNN завершено.")

if __name__ == "__main__":
    train()