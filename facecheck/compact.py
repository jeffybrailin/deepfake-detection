"""Single-image inference for the existing EfficientNetV2-B0 HDF5 weights."""
import h5py
import numpy as np
from lightweight import sigmoid as expit


class Encoder:
    def __init__(self, path):
        with h5py.File(path) as f:
            self.layers = [(name, [f[name][key][()] for key in f[name].attrs['weight_names']])
                           for name in f.attrs['layer_names'][2:]]
        self.down = {'stem_conv','block2a_expand_conv','block3a_expand_conv',
                     'block4a_dwconv2','block6a_dwconv2'}

    def __call__(self, image):
        x = (image / np.float32(255) - np.array([.485,.456,.406], 'f')) / np.array([.229,.224,.225], 'f')
        block = ''
        for name, weights in self.layers:
            prefix = name.split('_')[0]
            if prefix != block:
                block, skip = prefix, x
            if name.endswith('_bn'):
                scale, bias, mean, var = weights
                x = (x - mean) * (scale / np.sqrt(var + .001)) + bias
            elif name.endswith('_activation'):
                x = x * expit(x)
            elif name.endswith('_add'):
                x = x + skip
            elif name.endswith('se_squeeze'):
                spatial = x
                x = x.mean((0,1), keepdims=True)
            elif name.endswith('se_reshape'):
                continue
            elif name.endswith('se_excite'):
                x = spatial * x
            elif name.endswith(('_conv','_dwconv2','se_reduce','se_expand')):
                w = weights[0]
                if w.shape[0] == 1:
                    x = x @ w[0,0]
                else:
                    assert w.shape[0] == 3
                    stride = 2 if name in self.down else 1
                    pad = (2-stride,1)
                    z = np.pad(x,(pad,pad,(0,0)))
                    windows = np.lib.stride_tricks.sliding_window_view(z,(3,3),axis=(0,1))[::stride,::stride]
                    if name.endswith('_dwconv2'):
                        x = np.einsum('hwcij,ijc->hwc',windows,w[...,0])
                    else:
                        a = windows.transpose(0,1,3,4,2)
                        x = a.reshape(*a.shape[:2],-1) @ w.reshape(-1,w.shape[-1])
                if len(weights)==2:
                    x += weights[1]
                    x = expit(x) if name.endswith('expand') else x*expit(x)
            else:
                raise ValueError(name)
        return x.mean((0,1))[None,:]
