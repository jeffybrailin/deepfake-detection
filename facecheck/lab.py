import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
import mimetypes
mimetypes.add_type('font/woff2', '.woff2')
from flask import Flask,request,jsonify
from detector import Lab,ROOT,cv,np
from PIL import Image
from io import BytesIO
app=Flask(__name__, static_folder='static', static_url_path='/static')
app.config['MAX_CONTENT_LENGTH']=4*1024*1024+65536
service=Lab()
@app.get('/')
def home():
    return (ROOT/'index.html').read_text(encoding='utf8')
@app.errorhandler(413)
def too_big(e):
    return jsonify(error='Maximum upload size is 4 MB.'),413
@app.post('/detect')
def detect():
    if 'file' not in request.files:return jsonify(error='Choose a photo.'),400
    data=request.files['file'].read()
    if len(data)>4*1024*1024:return too_big(None)
    try:
        with Image.open(BytesIO(data)) as f:
            if f.format not in ('JPEG','PNG') or f.width*f.height>16000000:raise ValueError
            f.verify()
        im=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
        if im is None:raise ValueError
    except (OSError,ValueError,cv.error,Image.DecompressionBombError,SyntaxError):
        return jsonify(error='Use a valid JPEG or PNG up to 16 megapixels.'),400
    return jsonify(service.analyze(im))
if __name__=='__main__':app.run(host='127.0.0.1',port=5056,debug=False)
