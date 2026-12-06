"""Telegram long polling with a separate HTTP classifier."""
import os
import time
import logging
import httpx

LIMIT=20_000_000
HELP='Пришлите аудиофайл или голосовое сообщение с новостью на русском языке.'


class Bot:
    def __init__(self,client,token,server,api='https://api.telegram.org'):
        self.client=client
        self.api=f'{api}/bot{token}/'
        self.files=f'{api}/file/bot{token}/'
        self.server=server.rstrip('/')

    def call(self,method,**payload):
        response=self.client.post(self.api+method,json=payload)
        response.raise_for_status()
        obj=response.json()
        if not obj.get('ok'):
            raise RuntimeError('Telegram API отклонил запрос.')
        return obj['result']

    def classify(self,audio):
        if audio.get('duration',0)>180 or audio.get('file_size',0)>LIMIT:
            return 'Пришлите запись до 3 минут и до 20 МБ.'
        path=self.call('getFile',file_id=audio['file_id'])['file_path']
        data=bytearray()
        with self.client.stream('GET',self.files+path) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                data.extend(chunk)
                if len(data)>LIMIT:
                    return 'Максимальный размер — 20 МБ.'
        reply=self.client.post(self.server+'/predict',files={'audio':('voice',bytes(data),'application/octet-stream')})
        if reply.status_code in (413,422):
            return reply.json()['detail']
        reply.raise_for_status()
        result=reply.json()
        return f"Тема: {result['topic']} · код {int(result['label'])}\nРаспознано: {result['transcript'][:3600]}"

    def handle(self,update):
        message=update.get('message')
        if not message:
            return
        audio=message.get('voice') or message.get('audio')
        try:
            text=self.classify(audio) if audio else HELP
        except (httpx.HTTPError,ValueError,RuntimeError,KeyError):
            text='Не удалось обработать запись. Попробуйте ещё раз.'
        self.call('sendMessage',chat_id=message['chat']['id'],text=text)

    def poll(self):
        offset=0
        while True:
            try:
                for update in self.call('getUpdates',offset=offset,timeout=30,allowed_updates=['message']):
                    self.handle(update)
                    offset=update['update_id']+1
            except (httpx.HTTPError,RuntimeError):
                logging.warning('Сбой связи. Повтор через 5 секунд.')
                time.sleep(5)


if __name__=='__main__':
    with httpx.Client(timeout=240) as client:
        Bot(client,os.environ['TELEGRAM_BOT_TOKEN'],os.getenv('CLASSIFIER_URL','http://127.0.0.1:8000')).poll()
