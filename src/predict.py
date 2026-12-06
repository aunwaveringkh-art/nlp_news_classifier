"""Compatibility wrapper for text classification."""
import sys
from pathlib import Path
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from final.classic import NewsClassifier as _Classifier
from src.data_loader import CATEGORIES

class NewsClassifier(_Classifier):
    def get_label_name(self,label):
        return CATEGORIES.get(label,'Unknown')

if __name__=='__main__':
    model=NewsClassifier()
    label=model.predict(input('Текст новости: '))
    print(label,model.get_label_name(label))
