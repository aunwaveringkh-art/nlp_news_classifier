"""Fit and evaluate the word/character linear classifiers used on the server."""
from pathlib import Path
import json
import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             confusion_matrix, precision_recall_curve, auc)
from sklearn.preprocessing import label_binarize
from src.data_loader import load_data, preprocess_data, split_data, clean_text
from src.train import train_svm_calibrated
from src.stacking import train_specialist, PROBLEM_CLASSES

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT/'models'
OUT = ROOT/'evaluation'


def features(vectors, texts):
    return hstack([v.transform(texts) for v in vectors], format='csr')


def scores(base, specialist, X, hybrid=True):
    ranks = base.predict_proba(X)
    if hybrid:
        original = ranks.argmax(1)
        rows = np.flatnonzero(np.isin(original, PROBLEM_CLASSES))
        if len(rows):
            local = specialist.predict_proba(X[rows])
            use = local.max(1) > .5
            labels = specialist.classes_[local.argmax(1)][use]
            rows = rows[use]
            old = original[rows]
            ranks[rows, old], ranks[rows, labels] = ranks[rows, labels], ranks[rows, old]
    return ranks


class NewsClassifier:
    def __init__(self):
        self.vectors,self.base,self.specialist=joblib.load(MODELS/'classic.joblib')
        self.name=json.loads((MODELS/'selected.json').read_text())['model']

    def predict(self, text):
        X=features(self.vectors,[clean_text(text)])
        return int(scores(self.base,self.specialist,X,self.name=='svm_specialist').argmax(1)[0])


def train():
    tr,va,te,y,v,t=split_data(preprocess_data(load_data()))
    matrices, vectors=[], []
    for analyzer, grams, cap in [('word',(1,3),80000), ('char_wb',(3,5),50000)]:
        print('TF-IDF',analyzer,flush=True)
        vec=TfidfVectorizer(analyzer=analyzer,ngram_range=grams,max_features=cap,
                            max_df=.95,min_df=3,strip_accents='unicode',sublinear_tf=True,dtype=np.float32)
        matrices.append(vec.fit_transform(tr))
        vectors.append(vec)
    X=hstack(matrices,format='csr')
    del matrices
    V=features(vectors,va)
    base,_=train_svm_calibrated(X,y,V,v)
    expert,_=train_specialist(X,y,V,v)
    validation={'svm':f1_score(v,base.predict(V),average='macro'),
                'svm_specialist':f1_score(v,scores(base,expert,V).argmax(1),average='macro')}
    chosen=max(validation,key=validation.get)
    MODELS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    joblib.dump((vectors,base,expert),MODELS/'classic.joblib',compress=3)
    (MODELS/'selected.json').write_text(json.dumps({'model':chosen,'validation_macro_f1':validation},indent=2))
    T=features(vectors,te)
    for name in validation:
        ranks=scores(base,expert,T,name=='svm_specialist')
        pred=ranks.argmax(1)
        binary=label_binarize(t,classes=np.arange(11))
        areas=[]
        for k in range(11):
            p,r,_=precision_recall_curve(binary[:,k],ranks[:,k])
            areas.append(auc(r,p))
        metrics={'accuracy':accuracy_score(t,pred),'macro_f1':f1_score(t,pred,average='macro'),
                 'weighted_f1':f1_score(t,pred,average='weighted'),'macro_pr_auc':np.mean(areas),
                 'macro_average_precision':average_precision_score(binary,ranks),
                 'test_size':len(t),'errors':int(np.sum(t!=pred))}
        (OUT/f'{name}.json').write_text(json.dumps(metrics,indent=2))
        np.savetxt(OUT/f'cm_{name}.csv',confusion_matrix(t,pred),delimiter=',',fmt='%d')
        print(name,metrics,flush=True)


if __name__=='__main__':
    train()
