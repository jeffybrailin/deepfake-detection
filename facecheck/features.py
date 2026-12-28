import cv2 as cv,numpy as np
cv.setNumThreads(1)
def rgb(im,n):
    return cv.resize(cv.cvtColor(im,cv.COLOR_BGR2RGB),(n,n)).astype('float32')
def texture(im):
    # Describe local residuals and block spectra at a fixed resolution.
    g=cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(256,256)).astype('float32')
    out=[]
    for z in (g,cv.resize(g,(128,128),interpolation=cv.INTER_AREA)):
        d=z.reshape(len(z)//8,8,-1,8).transpose(0,2,1,3).reshape(-1,8,8)
        D=cv.dct(np.eye(8,dtype='float32'),flags=cv.DCT_ROWS).T
        a=np.abs(D@d@D.T).reshape(-1,64)[:,1:]
        out.extend([np.log1p(a.mean(0)),np.log1p(a.std(0))])
        for e in (cv.Laplacian(z,cv.CV_32F),z-cv.GaussianBlur(z,(5,5),1)):
            out.append(np.bincount(np.abs(e).round().clip(0,16).astype('uint8').ravel(),minlength=17)/z.size)
            out.append(np.abs(e).reshape(-1,8).mean(0))
    return np.concatenate(out)
if __name__=='__main__':
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    frame=pd.read_csv('manifest.csv')
    def read(h):
        return texture(cv.imread('samples/'+h+'.jpg'))
    with ThreadPoolExecutor(4) as pool:
        a=np.stack(list(pool.map(read,frame.sha256)))
    np.savez('texture.npz',features=a,ids=frame.sha256.to_numpy(str))
