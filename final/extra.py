"""ComplementNB experiment with 33 train-only TTS/ASR examples."""
import json
import joblib
import numpy as np
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_curve, auc
from sklearn.preprocessing import label_binarize
from final.classic import ROOT, MODELS, OUT, features
from src.data_loader import load_data,preprocess_data,split_data,clean_text


def train():
    tr,va,te,y,v,t=split_data(preprocess_data(load_data()))
    rows=json.loads((ROOT/'demo/augmentation.json').read_text(encoding='utf-8'))
    held=set(va)|set(te)
    assert all(r['transcript'] not in held and clean_text(r['reference']) not in held for r in rows)
    vectors=joblib.load(MODELS/'classic.joblib')[0]
    texts=np.concatenate((tr,[r['transcript'] for r in rows]))
    labels=np.r_[y,[r['label'] for r in rows]]
    nb=ComplementNB(alpha=.3)
    for i in range(0,len(labels),512):
        nb.partial_fit(features(vectors,texts[i:i+512]),labels[i:i+512],classes=np.arange(11))
    joblib.dump(nb,MODELS/'augmented_nb.joblib',compress=3)
    def score(data):
        return np.concatenate([nb.predict_proba(features(vectors,data[i:i+512])) for i in range(0,len(data),512)])
    valid=f1_score(v,score(va).argmax(1),average='macro')
    ranks=score(te)
    pred=ranks.argmax(1)
    binary=label_binarize(t,classes=np.arange(11))
    areas=[]
    for k in range(11):
        p,r,_=precision_recall_curve(binary[:,k],ranks[:,k])
        areas.append(auc(r,p))
    metrics={'accuracy':accuracy_score(t,pred),'macro_f1':f1_score(t,pred,average='macro'),
             'weighted_f1':f1_score(t,pred,average='weighted'),'macro_pr_auc':np.mean(areas),
             'validation_macro_f1':valid,'test_size':len(t)}
    (OUT/'augmented_nb.json').write_text(json.dumps(metrics,indent=2))
    np.savetxt(OUT/'cm_augmented_nb.csv',confusion_matrix(t,pred),delimiter=',',fmt='%d')


if __name__=='__main__':
    train()
