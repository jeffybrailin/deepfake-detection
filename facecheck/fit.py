"""Compare models on validation only. Freeze selection before scoring test."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='4',MKL_NUM_THREADS='2')
import numpy as np,pandas as pd,json,joblib,sys
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,confusion_matrix,accuracy_score,brier_score_loss,precision_score,recall_score
from scipy.special import logit
def metrics(y,p):
    b=p>=.5
    tn,fp,fn,tp=confusion_matrix(y,b,labels=[0,1]).ravel().tolist()
    return dict(n=len(y),accuracy=accuracy_score(y,b),auc=roc_auc_score(y,p),fpr=fp/(tn+fp),fnr=fn/(tp+fn),
                precision=precision_score(y,b,zero_division=0),recall=recall_score(y,b),brier=brier_score_loss(y,p),
                tn=tn,fp=fp,fn=fn,tp=tp)
def model(c):
    if c=='trees':
        return HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,l2_regularization=5,random_state=81,early_stopping=False)
    return make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=800))
def load(name):
    a=np.load(name+'.npz')
    assert len(set(a['ids']))==len(a['ids'])
    m=pd.read_csv('manifest.csv').set_index('sha256').loc[a['ids']]
    return m,a['features']
def train(name):
    m,x=load(name)
    y=m.fake.values
    t=m.split.values=='train'
    v=m.split.values=='validation'
    results={};best=-1
    for c in ([.001,.01,.1,'trees'] if name=='texture' else [.0001,.001,.01]):
        clf=model(c).fit(x[t],y[t])
        p=clf.predict_proba(x[v])[:,1]
        r=metrics(y[v],p)
        r['train_auc']=roc_auc_score(y[t],clf.predict_proba(x[t])[:,1])
        print(name,c,r,flush=True)
        results[str(c)]=r
        if r['auc']>best:
            best=r['auc']
            joblib.dump(clf,name+'.joblib')
    shuffled=np.random.default_rng(18).permutation(y[t])
    results['shuffled_control_auc']=roc_auc_score(y[v],model(.001).fit(x[t],shuffled).predict_proba(x[v])[:,1])
    json.dump(results,open(name+'_validation.json','w'),indent=2)
if __name__=='__main__':
    train(sys.argv[1])
