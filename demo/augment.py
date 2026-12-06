"""Generate train-only transcripts of 33 authored phrases, independent of the corpus."""
import argparse,json,subprocess,tempfile,wave
from pathlib import Path
from final.asr import Transcriber
HERE=Path(__file__).resolve().parent


def generate(voice):
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    from piper import PiperVoice
    asr=Transcriber()
    speaker=PiperVoice.load(voice)
    examples=[]
    for line in (HERE/'augmentation_sources.tsv').read_text(encoding='utf-8').splitlines():
        label,reference=line.split('\t',1)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'speech.wav'
            with wave.open(str(path),'wb') as sound:
                speaker.synthesize_wav(reference,sound)
            transcript=asr(path.read_bytes())
        examples.append(dict(label=int(label),reference=reference,transcript=transcript))
    (HERE/'augmentation.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('piper_model')
    generate(parser.parse_args().piper_model)
