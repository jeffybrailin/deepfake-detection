from fit import *
from score import logits
from scipy.special import expit
def combine():
    names=['texture','efficient']
    df=pd.read_csv('manifest.csv')
    df=df[df.split!='train'].set_index('sha256')
    z=[];clfs=[]
    for n in names:
        m,x=load(n)
        clf=joblib.load(n+'.joblib');clfs.append(clf)
        ids=m.index.get_indexer(df.index)
        assert min(ids)>=0
        z.append(logits(clf,x[ids]))
    z=np.stack(z,axis=1)
    v=df.split=='validation';c=df.split=='calibration';t=df.split=='test'
    # Fit a stack on validation. Fit final calibration independently.
    stack=LogisticRegression().fit(z[v],df.fake[v])
    raw=stack.decision_function(z)
    cal=LogisticRegression().fit(raw[c,None],df.fake[c])
    p=cal.predict_proba(raw[:,None])[:,1]
    # Select conservative tails using calibration only, with minimum support.
    def threshold(prob,y):
        for q in np.arange(.70,.996,.005):
            keep=prob>=q
            if keep.sum()>=60 and y[keep].mean()>=.97:return float(q)
        return 1.01
    lo=1-threshold(1-p[c],1-df.fake.values[c]);hi=threshold(p[c],df.fake.values[c])
    r=metrics(df.fake[t],p[t])
    r.update(low=lo,high=hi)
    real=p[t]<=lo;fake=p[t]>=hi
    r['accepted_real']=int(sum(real));r['accepted_fake']=int(sum(fake))
    r['real_claim_errors']=int(sum(df.fake.values[t][real]))
    r['fake_claim_errors']=int(sum(1-df.fake.values[t][fake]))
    r['inconclusive']=int(sum(~(real|fake)))
    r['coverage']=float((real|fake).mean())
    print(r)
    json.dump(r,open('stack.json','w'),indent=2)
    joblib.dump((clfs,stack,cal,lo,hi),'stack.joblib')
    pd.DataFrame(dict(y=df.fake[t],score=p[t])).to_csv('stack_test.csv')
if __name__=='__main__':combine()
