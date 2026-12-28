from lab import app,service,cv,np
import pandas as pd,io,json
c=app.test_client()
assert c.get('/').status_code==200 and c.post('/detect').status_code==400
def upload(data):return c.post('/detect',data={'file':(io.BytesIO(data),'x.jpg')})
assert upload(b'bad').status_code==400
assert upload(cv.imencode('.jpg',np.zeros((260,260,3),np.uint8))[1].tobytes()).json['result']=='NO_FACE'
assert upload(cv.imencode('.png',np.zeros((50,50,3),np.uint8))[1].tobytes()).json['result']=='INSUFFICIENT_EVIDENCE'
df=pd.read_csv('stack_test.csv')
out=[]
for r in pd.concat([df.nsmallest(3,'score'),df.nlargest(3,'score'),df.sample(6,random_state=8)]).itertuples():
    data=open('samples/'+r.sha256+'.jpg','rb').read()
    direct=service.score_crop(cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR))
    assert abs(direct-r.score)<.0001,(direct,r.score)
    resp=upload(data)
    assert resp.status_code==200
    out.append(dict(fake=r.y,offline=r.score,app=resp.json))
print('Passed: home, missing file, invalid, blank, tiny, 12 score parity and upload checks')
json.dump(out,open('checks_app.json','w'),indent=2)
