from lab import app,service,cv
import hashlib
import io,json,pandas as pd
d=pd.read_csv('stack_test.csv')
# Reuse scores only if decoded pixel bytes match an already scored crop exactly.
def key(im):return (im.shape,hashlib.sha256(im.tobytes()).digest())
cache={key(cv.imread("samples/"+r.sha256+".jpg")):r.score for r in d.itertuples()}
original=service.score_crop
def cached(im):
    k=key(im)
    return cache[k] if k in cache else original(im)
service.score_crop=cached
c=app.test_client()
rows=[]
for r in d.itertuples():
    with open('samples/'+r.sha256+'.jpg','rb') as f:
        resp=c.post('/detect',data={'file':(io.BytesIO(f.read()),'photo.jpg')})
    assert resp.status_code==200
    rows.append([r.y,resp.json['result']])
table=pd.DataFrame(rows,columns=['fake','result'])
t=pd.crosstab(table.fake,table.result)
print(t.to_string())
t.to_csv('app_cached.csv')
