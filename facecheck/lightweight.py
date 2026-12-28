import json, zlib, base64
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x,-80,80)))

class Head:
    def __init__(self,path):
        (self.trees,self.base,mean,scale,self.linear,self.stack,self.cal,self.lo,self.hi) = json.loads(
            zlib.decompress(base64.b64decode(path.read_bytes())))
        self.mean=np.array(mean)
        self.scale=np.array(scale)

    def predict(self,features,embedding):
        value=self.base
        for tree in self.trees:
            node=tree[0]
            while len(node)>1:
                col,cut,left,right=node
                node=tree[left if features[col]<=cut else right]
            value+=node[0]
        x=embedding.copy()
        x-=self.mean
        x/=self.scale
        w,b=self.linear
        probs=sigmoid([value,np.dot(x,w)+b])
        p=np.clip(probs,1e-7,1-1e-7)
        raw=np.dot(np.log(p/(1-p)),self.stack[0])+self.stack[1]
        return float(sigmoid(raw*self.cal[0][0]+self.cal[1])),probs.tolist()
