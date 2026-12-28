"""Experimental crop scoring. No model or weights are downloaded at runtime."""
from pathlib import Path
import time
import joblib
from features import cv, np, rgb, texture
from quality import faces
from threading import Lock
from scipy.special import logit
from policy import (
    decide, MODEL_VERSION, CALIBRATION, LIMITATION,
    STANDARD_THRESHOLD, WEAK_LOW, WEAK_HIGH,
)
ROOT = Path(__file__).resolve().parent


class Lab:
    def __init__(self):
        # Only load the locally trained, trusted artifact shipped with this package.
        self.clfs, self.stack, self.cal, self.lo, self.hi = joblib.load(ROOT / 'stack.joblib')
        self.name = 'Texture + EfficientNetV2-B0'
        self.d = cv.FaceDetectorYN.create(str(ROOT / 'yunet.onnx'), '', (260, 260), .7)
        self.lock = Lock()
        import tensorflow as tf
        self.net = tf.keras.applications.EfficientNetV2B0(
            include_top=False, pooling='avg', input_shape=(128, 128, 3),
            weights=str(ROOT / 'eff.h5'))
        self.encode = tf.function(lambda x: self.net(x, training=False))

    def score_parts(self, im):
        vectors = [texture(im)[None, :], self.encode(rgb(im, 128)[None, ...]).numpy()]
        probs = []
        logits = []
        for c, x in zip(self.clfs, vectors):
            branch = float(c.predict_proba(x)[0, 1])
            probs.append(branch)
            logits.append(logit(np.clip(branch, 1e-7, 1 - 1e-7)))
        raw = self.stack.decision_function(np.array(logits)[None, :])
        combined = float(self.cal.predict_proba(raw[:, None])[0, 1])
        return combined, probs

    def score_crop(self, im):
        return self.score_parts(im)[0]

    def analyze(self, im):
        started = time.perf_counter()
        with self.lock:
            h, w = im.shape[:2]

            def finish(result, **extra):
                body = {
                    'result': result,
                    'model': self.name,
                    'model_version': MODEL_VERSION,
                    'calibration': CALIBRATION,
                    'width': int(w),
                    'height': int(h),
                    'duration_ms': int(round((time.perf_counter() - started) * 1000)),
                    'note': LIMITATION,
                }
                body.update(extra)
                return body

            if min(h, w) < 96:
                return finish('INSUFFICIENT_EVIDENCE')
            ratio = min(1, 1000 / max(w, h))
            view = im
            if ratio < 1:
                view = cv.resize(im, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
            found = faces(self.d, view)
            if found is None or len(found) == 0:
                return finish('NO_FACE', faces=0)
            if len(found) != 1:
                return finish('MULTIPLE_FACES', faces=int(len(found)))
            x, y, bw, bh = map(float, found[0, :4])
            if min(bw, bh) < 64:
                return finish('INSUFFICIENT_EVIDENCE', faces=1)
            height, width = view.shape[:2]
            side = min(int(1.45 * max(bw, bh)), height, width)
            left = int(np.clip(x + bw / 2 - side / 2, 0, width - side))
            top = int(np.clip(y + bh / 2 - side / 2, 0, height - side))
            crop = view[top:top + side, left:left + side]
            if height == width and min(bw, bh) > .40 * height:
                crop = view
            p, probs = self.score_parts(crop)
            if not np.isfinite(p):
                return finish('INCONCLUSIVE', faces=1)
            choice = decide(p, self.lo, self.hi)
            return finish(
                choice['standard']['result'],
                strength=choice['standard']['strength'],
                fake_score=round(p, 5),
                faces=1,
                scored_width=int(crop.shape[1]),
                scored_height=int(crop.shape[0]),
                branches={
                    'texture': round(probs[0], 5),
                    'efficientnet_v2_b0': round(probs[1], 5),
                },
                modes=choice,
                thresholds={
                    'standard': STANDARD_THRESHOLD,
                    'weak_low': WEAK_LOW,
                    'weak_high': WEAK_HIGH,
                    'strict_low': float(self.lo),
                    'strict_high': float(self.hi),
                },
            )
