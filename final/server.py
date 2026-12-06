from contextlib import asynccontextmanager
from threading import Lock
from fastapi import FastAPI, File, HTTPException, UploadFile
from final.asr import Transcriber, BadAudio, MAX_BYTES
from final.classic import NewsClassifier

TOPICS=('Климат и природа','Конфликты','Культура','Экономика','Светская хроника',
        'Здоровье','Политика','Наука','Общество','Спорт','Путешествия')


@asynccontextmanager
async def startup(app):
    app.state.asr=Transcriber()
    app.state.classifier=NewsClassifier()
    app.state.lock=Lock()
    yield


app=FastAPI(title='Тематика голосовых новостей',lifespan=startup)


@app.get('/health')
def health():
    return {'ready':True,'model':app.state.classifier.name}


@app.post('/predict')
def predict(audio:UploadFile=File(...)):
    data=audio.file.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES:
        raise HTTPException(413,'Максимальный размер — 20 МБ.')
    try:
        with app.state.lock:
            transcript=app.state.asr(data)
            label=app.state.classifier.predict(transcript)
    except BadAudio as exc:
        raise HTTPException(422,str(exc)) from exc
    return {'label':label,'topic':TOPICS[label],'transcript':transcript,'model':app.state.classifier.name}
