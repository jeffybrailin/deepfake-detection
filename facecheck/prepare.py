"""Build balanced manifests. Preserve publisher splits, remove byte duplicates."""
import pyarrow.parquet as pq, numpy as np, hashlib, json, csv, random
from pathlib import Path
from collections import Counter,defaultdict
rng=random.Random(2901)
files=json.load(open('checks.json'))
seen={}; groups=defaultdict(list); stats=Counter()
for f in files:
    p=Path(f['path'])
    with p.open('rb') as fp:
        if hashlib.file_digest(fp,'sha256').hexdigest()!=f['lfs']['oid']:raise ValueError(p)
    partition=p.name.split('-')[0]
    i=0
    for batch in pq.ParquetFile(p).iter_batches(256):
        for item in batch.to_pylist():
            data=item['image']['bytes']
            h=hashlib.sha256(data).hexdigest()
            assert item['label'] in (0,1)
            y=1-item['label']
            if h in seen:
                owner,label=seen[h]
                stats['duplicate '+owner+' '+partition]+=1
                if y!=label: raise ValueError('conflicting labels '+h)
            else:
                seen[h]=(partition,y)
                groups[partition,y].append((str(p),i,y,h))
            i+=1
    print(p,i,flush=True)
rows=[]
for (s,y),items in sorted(groups.items()):
    rng.shuffle(items)
    stats[s+str(y)]=len(items)
    for rank,row in enumerate(items[:dict(train=10000,validation=2000,test=1000)[s]]):
        dest='calibration' if s=='validation' and rank>=1000 else s
        rows.append((dest,rank%1000 if s=='validation' else rank,*row))
rng.shuffle(rows)
with open('manifest.csv','w',newline='') as out:
    w=csv.writer(out);w.writerow(['split','rank','file','row','fake','sha256']);w.writerows(rows)
print(stats)
json.dump(stats,open('audit.json','w'),indent=2)
wanted={(p,i):h for _,_,p,i,_,h in rows}
Path('samples').mkdir(exist_ok=True)
for f in files:
    i=0
    for batch in pq.ParquetFile(f['path']).iter_batches(256):
        for im in batch.column(0).to_pylist():
            h=wanted.get((f['path'],i))
            if h: Path('samples',h+'.jpg').write_bytes(im['bytes'])
            i+=1
