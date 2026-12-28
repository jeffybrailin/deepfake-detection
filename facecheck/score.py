from fit import *
from scipy.special import expit
def logits(clf,x):
    return logit(np.clip(clf.predict_proba(x)[:,1],1e-7,1-1e-7))
def score():
    m,a=load('baseline')
    ids=m.index
    y=m.fake.values
    report={'original':metrics(y,a[:,0])}
    preds=pd.DataFrame({'fake':y,'original':a[:,0]},index=ids)
    names=['texture','efficient']
    val={n:max(v['auc'] for v in json.load(open(n+'_validation.json')).values() if isinstance(v,dict)) for n in names}
    winner=max(val,key=val.get)
    for name in names:
        m,x=load(name)
        clf=joblib.load(name+'.joblib')
        c=m.split=='calibration'
        z=logits(clf,x[c]).reshape(-1,1)
        cal=LogisticRegression(C=1).fit(z,m.fake.values[c])
        idx=m.index.get_indexer(ids)
        assert min(idx)>=0 and (m.iloc[idx].split=='test').all() and np.array_equal(m.iloc[idx].fake,y)
        raw=logits(clf,x[idx])
        p=cal.predict_proba(raw.reshape(-1,1))[:,1]
        preds[name]=p
        report[name+'_raw']=metrics(y,expit(raw))
        report[name]=metrics(y,p)
        keep=(p<=.05)|(p>=.95)
        report[name]['coverage_05_95']=float(keep.mean())
        report[name]['accepted_errors']=int(((p>=.5)!=y)[keep].sum())
        if name==winner:
            joblib.dump((name,clf,cal),'candidate.joblib')
    report['winner_by_validation_auc']=winner
    print(report)
    preds.to_csv('predictions.csv')
    json.dump(report,open('results.json','w'),indent=2)
if __name__=='__main__':score()
