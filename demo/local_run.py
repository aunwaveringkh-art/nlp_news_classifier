"""Loopback Telegram API fixture, real HTTP server, ASR and classifier."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import httpx
from final.bot import Bot

HERE=Path(__file__).resolve().parent


def run():
    trace=[]
    audio=(HERE/'sport.ogg').read_bytes()

    class TelegramFixture(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_GET(self):
            if self.path!='/file/botLOCAL/sport.ogg':
                self.send_error(404)
                return
            trace.append({'event':'download','bytes':len(audio)})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(audio)

        def do_POST(self):
            obj=json.loads(self.rfile.read(int(self.headers['content-length'])))
            if self.path=='/botLOCAL/getFile':
                result={'file_path':'sport.ogg'}
                trace.append({'event':'getFile','file_id':obj['file_id']})
            elif self.path=='/botLOCAL/sendMessage':
                result={'message_id':2}
                trace.append({'event':'sendMessage','text':obj['text']})
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'ok':True,'result':result}).encode())

    with ThreadingHTTPServer(('127.0.0.1',0),TelegramFixture) as tg:
        threading.Thread(target=tg.serve_forever,daemon=True).start()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port=sock.getsockname()[1]
        api=f'http://127.0.0.1:{port}'
        worker=subprocess.Popen([sys.executable,'-m','uvicorn','final.server:app','--host','127.0.0.1','--port',str(port)],cwd=HERE.parent)
        try:
            def capture(response):
                if str(response.request.url)==api+'/predict' and response.is_success:
                    response.read()
                    trace.append({'event':'predict','http_status':response.status_code,'payload':response.json()})
            with httpx.Client(timeout=240,trust_env=False,event_hooks={'response':[capture]}) as client:
                for _ in range(120):
                    if worker.poll() is not None:
                        raise RuntimeError('Сервер остановился при запуске.')
                    try:
                        if client.get(api+'/health').is_success:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(.5)
                else:
                    raise RuntimeError('Сервер не готов.')
                bot=Bot(client,'LOCAL',api,f'http://127.0.0.1:{tg.server_port}')
                bot.handle({'update_id':1,'message':{'chat':{'id':42},'voice':{'file_id':'example'}}})
                assert [e['event'] for e in trace]==['getFile','download','predict','sendMessage']
                assert trace[2]['payload']['label']==9 and 'Спорт' in trace[-1]['text']
                assert client.post(api+'/predict',files={'audio':('empty',b'')}).status_code==422
                print(trace[-1]['text'])
        finally:
            worker.terminate()
            worker.wait(timeout=30)
            tg.shutdown()
    (HERE/'local_run.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    run()
