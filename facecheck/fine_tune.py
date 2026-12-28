"""Candidate GPU trainer. Does not replace stack.joblib or eff.h5.

Writes checkpoints under SAVE_DIR only. A saved checkpoint is not the active
model until a separate comparison promotes it. Running this file is training.
Leaving it unchanged is not training.
"""
from pathlib import Path
import tensorflow as tf,pandas as pd,os
tf.keras.utils.set_random_seed(2901)
save=Path(os.getenv('SAVE_DIR','gpu_checkpoints'))
save.mkdir(parents=True,exist_ok=True)
df=pd.read_csv('manifest.csv')
def dataset(split):
    s=df[df.split==split]
    d=tf.data.Dataset.from_tensor_slices(([f'samples/{h}.jpg' for h in s.sha256],s.fake.to_numpy('float32')))
    if split=='train': d=d.shuffle(len(s),seed=2901)
    def decode(p,y):
        x=tf.io.decode_image(tf.io.read_file(p),channels=3,expand_animations=False)
        x=tf.image.resize(x,[224,224])
        if split=='train':
            x=tf.image.random_flip_left_right(x)
            x=tf.image.random_brightness(x,8)
            x=tf.clip_by_value(x,0,255)
        return x,y
    return d.map(decode,num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
train,val=dataset('train'),dataset('validation')
base=tf.keras.applications.EfficientNetV2B0(weights='eff.h5',include_top=False,pooling='avg',input_shape=(224,224,3))
base.trainable=False
x=tf.keras.Input((224,224,3))
out=tf.keras.layers.Dense(1,activation='sigmoid',kernel_regularizer=tf.keras.regularizers.l2(.0001))(tf.keras.layers.Dropout(.4)(base(x,training=False)))
net=tf.keras.Model(x,out)
for name,lr,epochs in [('head',.0003,8),('tune',.00001,20)]:
    if name=='tune':
        base.trainable=True
        for i,l in enumerate(base.layers):
            l.trainable=i>=len(base.layers)-40 and not isinstance(l,tf.keras.layers.BatchNormalization)
    net.compile(tf.keras.optimizers.AdamW(learning_rate=lr),loss='binary_crossentropy',metrics=[tf.keras.metrics.AUC(name='auc')])
    c=tf.keras.callbacks
    path=save/(name+'.weights.h5')
    if not (save/(name+'.done')).exists():
        net.fit(train,validation_data=val,epochs=epochs,callbacks=[
            c.BackupAndRestore(str(save/(name+'_resume'))),c.CSVLogger(str(save/(name+'.csv')),append=True),
            c.ModelCheckpoint(str(path),monitor='val_auc',mode='max',save_best_only=True,save_weights_only=True),
            c.EarlyStopping(monitor='val_auc',mode='max',patience=3,restore_best_weights=True)])
        (save/(name+'.done')).touch()
    net.load_weights(path)
    net.save(save/(name+'.keras'))
