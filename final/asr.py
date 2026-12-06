"""Russian speech recognition for Telegram voice notes and audio files."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from vosk import Model, KaldiRecognizer, SetLogLevel

MODEL=Path(__file__).resolve().parents[1]/'models/vosk-model-small-ru-0.22'
MAX_BYTES=20_000_000
MAX_SECONDS=180


class BadAudio(ValueError):
    pass


class Transcriber:
    def __init__(self):
        SetLogLevel(-1)
        self.model=Model(str(os.getenv('VOSK_MODEL_PATH',MODEL)))

    def __call__(self,data):
        if not data or len(data)>MAX_BYTES:
            raise BadAudio('Нужен непустой файл до 20 МБ.')
        try:
            pcm=subprocess.run(['ffmpeg','-nostdin','-v','error','-protocol_whitelist','pipe',
                                '-i','pipe:0','-map','0:a:0','-t',str(MAX_SECONDS+1),'-ac','1',
                                '-ar','16000','-f','s16le','pipe:1'],input=data,capture_output=True,
                               timeout=60,check=True).stdout
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            raise BadAudio('Не удалось декодировать аудио.') from exc
        if len(pcm)>MAX_SECONDS*32000:
            raise BadAudio('Длительность записи должна быть до 3 минут.')
        recognizer=KaldiRecognizer(self.model,16000)
        segments=[]
        for i in range(0,len(pcm),8000):
            if recognizer.AcceptWaveform(pcm[i:i+8000]):
                segments.append(json.loads(recognizer.Result())['text'])
        segments.append(json.loads(recognizer.FinalResult())['text'])
        text=' '.join(s for s in segments if s)
        if not text:
            raise BadAudio('Речь не распознана.')
        return text


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('audio',type=Path)
    with parser.parse_args().audio.open('rb') as f:
        print(Transcriber()(f.read(MAX_BYTES+1)))
