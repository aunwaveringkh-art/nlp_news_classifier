import os
import joblib
import numpy as np
from scipy.sparse import hstack
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
sys.path.append(BASE_DIR)

from src.data_loader import clean_text, CATEGORIES

class NewsClassifier:
    def __init__(self):
        print("[INFO] Загрузка классификатора...")
        self.vectorizers = joblib.load(os.path.join(RESULTS_DIR, "vectorizers.pkl"))
        self.model = joblib.load(os.path.join(RESULTS_DIR, "svm_model.pkl"))
        
    def predict(self, text: str) -> int:
        """Принимает сырой текст, возвращает int-лейбл (0-10)."""
        # 1. Очищаем текст так же, как при обучении
        cleaned = clean_text(text)
        
        # 2. Векторизуем
        X_w = self.vectorizers['word'].transform([cleaned])
        X_c = self.vectorizers['char'].transform([cleaned])
        X_sparse = hstack([X_w, X_c]).tocsr()
        
        # 3. Предсказываем
        pred = self.model.predict(X_sparse)[0]
        return int(pred)
    
    def get_label_name(self, label: int) -> str:
        """Возвращает человекочитаемое название класса."""
        return CATEGORIES.get(label, "Unknown")

# --- Блок для тестирования ---
if __name__ == "__main__":
    classifier = NewsClassifier()
    
    # Тестовые примеры
    test_texts = [
        "Сборная России по футболу выиграла матч со счетом 3:0",
        "Центральный банк повысил ключевую ставку до 16%",
        "В Москве открылась выставка современного искусства"
    ]
    
    for text in test_texts:
        label = classifier.predict(text)
        name = classifier.get_label_name(label)
        print(f"Текст: {text[:50]}...")
        print(f"  --> Предсказанный класс: {label} ({name})\n")