"""Export the trusted training pipeline for NumPy-only inference."""
from pathlib import Path
import joblib, json, zlib, base64
def linear(m):
    return [m.coef_[0].tolist(),float(m.intercept_[0])]
if __name__=='__main__':
    (a,b),s,c,l,h=joblib.load('stack.joblib')
    trees=[]
    for (predictor,) in a._predictors:
        tree=[]
        for n in predictor.nodes:
            assert not n['is_categorical']
            tree.append([float(n['value'])] if n['is_leaf'] else
                        [int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right'])])
        trees.append(tree)
    obj=[trees,float(a._baseline_prediction.item()),b[0].mean_.tolist(),b[0].scale_.tolist(),
         linear(b[1]),linear(s),linear(c),l,h]
    Path('head.b64').write_bytes(base64.b64encode(zlib.compress(json.dumps(obj).encode())))
