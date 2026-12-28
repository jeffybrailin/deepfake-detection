from features import cv,np
import pandas as pd,json
def detector():
    return cv.FaceDetectorYN.create('yunet.onnx','',(260,260),.7)
def faces(d,im):
    h,w=im.shape[:2]
    d.setInputSize((w,h))
    return d.detect(im)[1]
def sharp(im):
    return float(cv.Laplacian(cv.cvtColor(im,cv.COLOR_BGR2GRAY),cv.CV_32F).var())
if __name__=='__main__':
    df=pd.read_csv('manifest.csv')
    d=detector()
    q=[]
    for r in df[df.split=='validation'].itertuples():
        im=cv.imread('samples/'+r.sha256+'.jpg')
        a=faces(d,im)
        inner=None
        if a is not None and len(a):
            x,y,w,h=a[0,:4].astype(int)
            box=im[max(0,y):y+h,max(0,x):x+w]
            if box.size: inner=sharp(box)
        q.append((r.fake,sharp(im),inner))
    df=pd.DataFrame(q,columns=['fake','whole','inner'])
    print(df.groupby('fake').describe().to_string())
    for k in [5,10,20,40,80]:
        print('hypothetical blur cutoff',k,'whole rejects',(df.whole<k).sum(),'inner rejects excluding missed faces',(df.inner<k).sum())
