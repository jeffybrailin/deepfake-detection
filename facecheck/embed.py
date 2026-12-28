import os
os.environ['TF_NUM_INTRAOP_THREADS']='6'
os.environ['TF_NUM_INTEROP_THREADS']='1'
import tensorflow as tf,numpy as np,pandas as pd,cv2 as cv,sys
from features import rgb
from pathlib import Path
def embed(base=False):
    n=224 if base else 128
    prefix='baseline' if base else 'efficient'
    df=pd.read_csv('manifest.csv')
    df=df[df.split=='test'] if base else df[(df.split!='train')|(df['rank']<5000)]
    model=(tf.keras.models.load_model('original.keras',compile=False) if base else
           tf.keras.applications.EfficientNetV2B0(include_top=False,pooling='avg',input_shape=(n,n,3),weights='eff.h5'))
    infer=tf.function(lambda x:model(x,training=False),reduce_retracing=True)
    res=[]
    for start in range(0,len(df),512):
        ids=df.sha256.iloc[start:start+512].to_numpy(str)
        file=Path(f'{prefix}_{start}.npz')
        if file.exists():
            z=np.load(file)
            assert np.array_equal(z['ids'],ids)
            res.append(z['features'])
            continue
        x=np.stack([rgb(cv.imread('samples/'+h+'.jpg'),n) for h in ids])
        a=np.concatenate([infer(x[i:i+32]).numpy() for i in range(0,len(ids),32)])
        np.savez(file,ids=ids,features=a)
        print(prefix,start+len(ids),flush=True)
        res.append(a)
    np.savez(prefix+'.npz',ids=df.sha256.to_numpy(str),features=np.concatenate(res))
if __name__=='__main__':
    embed(True)
    embed()
