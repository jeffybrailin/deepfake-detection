from pathlib import Path
import hashlib,json,urllib.request,shutil
def fetch(url,p,h,kind='sha256'):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    def check(f):
        with f.open('rb') as fd:return hashlib.file_digest(fd,kind).hexdigest()==h
    if p.exists() and check(p):return
    tmp=p.with_suffix('.part')
    print('Download',p,flush=True)
    with urllib.request.urlopen(url,timeout=180) as r,tmp.open('wb') as w:shutil.copyfileobj(r,w)
    if not check(tmp):raise RuntimeError('Checksum mismatch '+str(p))
    tmp.replace(p)
if __name__=='__main__':
    for f in json.load(open('checks.json')):
        fetch('https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP/resolve/5ffb6ee50811ff9e345e31c0723989102407182c/'+f['path'],f['path'],f['lfs']['oid'])
    fetch('https://media.githubusercontent.com/media/Aswini51/DeepFake-Detection-Using-Vision-AI/main/model/deepfake_model.keras','original.keras','265e9cd55e145edd48a4f715ecdb3d2f02d6357223be2324dee469f862ac666f')
