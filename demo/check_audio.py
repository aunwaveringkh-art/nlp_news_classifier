from pathlib import Path
import json
from final.asr import Transcriber
from final.classic import NewsClassifier
from src.data_loader import clean_text
HERE=Path(__file__).resolve().parent


def distance(a,b):
    previous=list(range(len(b)+1))
    for i,word in enumerate(a,1):
        row=[i]
        for j,other in enumerate(b,1):
            row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(word!=other)))
        previous=row
    return previous[-1]


def main():
    asr=Transcriber()
    classifier=NewsClassifier()
    rows=[]
    for name,(expected,reference) in json.loads((HERE/'references.json').read_text(encoding='utf-8')).items():
        text=asr((HERE/f'{name}.ogg').read_bytes())
        words=clean_text(reference).split()
        rows.append(dict(file=name,expected_label=expected,predicted_label=classifier.predict(text),
                         reference=reference,transcript=text,words=len(words),edits=distance(words,clean_text(text).split())))
    data={'wer':sum(r['edits'] for r in rows)/sum(r['words'] for r in rows),'examples':rows}
    content=json.dumps(data,ensure_ascii=False,indent=2)
    print(content)
    (HERE/'asr_check.json').write_text(content,encoding='utf-8')


if __name__=='__main__':
    main()
