"""
Retrain the skin lesion classifier using MobileNetV2 pretrained on ImageNet.

- Stratified 70/15/15 train/validation/test split (seed 42); the test set is never
  used for training or for choosing the threshold.
- Class weights correct for the benign/malignant imbalance.
- Stage 1 trains only a new output layer on top of the frozen pretrained network;
  stage 2 fine-tunes the top of the network with a small learning rate.
- The decision threshold is picked on the validation set (Youden's J).
- The model takes the same input as the website already sends: RGB 224x224 scaled to [0, 1].

Outputs (in this folder):
  skin_lesion_mobilenetv2.keras   the trained model
  model_metrics.json              threshold, test-set metrics for new and old model, split lists
"""
import os, json, time, random
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), 'archive', 'Skin_Classification _for best Results', 'organized_skin_lession')
OUT_MODEL = os.path.join(HERE, 'skin_lesion_mobilenetv2.keras')
OUT_METRICS = os.path.join(HERE, 'model_metrics.json')
OLD_MODEL = os.path.join(HERE, 'skin_lesion_classifier.h5')
IMG = 224
BATCH = 32


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_image(path):
    # Same loading/resizing as the website's preprocess_image()
    return np.asarray(Image.open(path).convert('RGB').resize((IMG, IMG)), dtype=np.uint8)


# ---------- data ----------
paths, labels = [], []
for label, cls in [(0, 'benign'), (1, 'malignant')]:
    folder = os.path.join(DATA_DIR, cls)
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            paths.append(os.path.join(folder, f)); labels.append(label)
labels = np.array(labels)
log(f"found {len(paths)} images: benign {np.sum(labels == 0)}, malignant {np.sum(labels == 1)}")

idx = np.arange(len(paths))
tr, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=SEED)
log(f"split: train {len(tr)}, val {len(va)}, test {len(te)}")

X = np.stack([load_image(p) for p in paths])
log("images loaded into memory")

augment = keras.Sequential([
    layers.RandomFlip('horizontal_and_vertical'),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
])


def make_ds(ids, training):
    ds = tf.data.Dataset.from_tensor_slices((X[ids], labels[ids].astype('float32')))
    if training:
        ds = ds.shuffle(len(ids), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(lambda x, y: (tf.clip_by_value(augment(x, training=True), 0.0, 1.0), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


train_ds, val_ds, test_ds = make_ds(tr, True), make_ds(va, False), make_ds(te, False)

n_pos = np.sum(labels[tr] == 1); n_neg = np.sum(labels[tr] == 0)
class_weight = {0: len(tr) / (2.0 * n_neg), 1: len(tr) / (2.0 * n_pos)}
log(f"class weights: {class_weight}")

# ---------- model ----------
base = keras.applications.MobileNetV2(include_top=False, weights='imagenet', input_shape=(IMG, IMG, 3))
base.trainable = False

inputs = keras.Input((IMG, IMG, 3), name='image_0_1')
x = layers.Rescaling(2.0, offset=-1.0, name='to_minus1_1')(inputs)   # [0,1] -> [-1,1] as MobileNetV2 expects
x = base(x, training=False)                                          # keep BatchNorm in inference mode
x = layers.GlobalAveragePooling2D(name='gap')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation='sigmoid', name='malignant_prob')(x)
model = keras.Model(inputs, outputs, name='skin_lesion_mobilenetv2')

metrics = [keras.metrics.AUC(name='auc'), keras.metrics.Recall(name='recall'), 'accuracy']

# Stage 1: train the new head only
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy', metrics=metrics)
log("stage 1: training new output layer (pretrained network frozen)")
model.fit(train_ds, validation_data=val_ds, epochs=8, class_weight=class_weight, verbose=2,
          callbacks=[keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=3,
                                                   restore_best_weights=True)])

# Stage 2: fine-tune the top of the network
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-5), loss='binary_crossentropy', metrics=metrics)
log("stage 2: fine-tuning top 40 layers")
model.fit(train_ds, validation_data=val_ds, epochs=14, class_weight=class_weight, verbose=2,
          callbacks=[keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=4,
                                                   restore_best_weights=True)])

# ---------- threshold on validation ----------
def scores(m, ids):
    return m.predict(X[ids].astype('float32') / 255.0, batch_size=BATCH, verbose=0)[:, 0]

val_s = scores(model, va)
fpr, tpr, thr = roc_curve(labels[va], val_s)
best = np.argmax(tpr - fpr)
threshold = float(np.clip(thr[best], 0.05, 0.95))
log(f"chosen threshold on validation (Youden J): {threshold:.3f}")


def evaluate(s, y, t):
    pred = (s >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        'threshold': round(float(t), 3),
        'accuracy': round((tp + tn) / len(y) * 100, 1),
        'sensitivity': round(rec * 100, 1),
        'specificity': round(tn / (tn + fp) * 100, 1) if tn + fp else 0.0,
        'precision': round(prec * 100, 1),
        'f1_score': round((2 * prec * rec / (prec + rec)) * 100, 1) if prec + rec else 0.0,
        'auc_roc': round(float(roc_auc_score(y, s)), 3),
        'confusion_matrix': {'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn},
    }


y_te = labels[te]
new_s = scores(model, te)
result = {
    'model_file': os.path.basename(OUT_MODEL),
    'threshold': round(threshold, 3),
    'test_size': int(len(te)),
    'test_benign': int(np.sum(y_te == 0)),
    'test_malignant': int(np.sum(y_te == 1)),
    'new_model': evaluate(new_s, y_te, threshold),
    'new_model_at_0_5': evaluate(new_s, y_te, 0.5),
}
fpr_t, tpr_t, _ = roc_curve(y_te, new_s)
keep = np.linspace(0, len(fpr_t) - 1, min(30, len(fpr_t))).astype(int)
result['roc_curve'] = {'fpr': [round(float(v), 3) for v in fpr_t[keep]],
                       'tpr': [round(float(v), 3) for v in tpr_t[keep]]}

if os.path.exists(OLD_MODEL):
    old = keras.models.load_model(OLD_MODEL, compile=False)
    old_s = scores(old, te)
    result['old_model_at_0_5'] = evaluate(old_s, y_te, 0.5)
    result['old_model_note'] = ('The old CNN was trained on about 80% of these same images, '
                                'so its test numbers are optimistic.')

result['split'] = {
    'train': [os.path.basename(paths[i]) for i in tr],
    'val': [os.path.basename(paths[i]) for i in va],
    'test': [os.path.basename(paths[i]) for i in te],
}

model.save(OUT_MODEL)
with open(OUT_METRICS, 'w') as f:
    json.dump(result, f, indent=2)

log("saved " + OUT_MODEL)
log("NEW model (test set, chosen threshold): " + json.dumps(result['new_model']))
log("NEW model (test set, threshold 0.5):    " + json.dumps(result['new_model_at_0_5']))
if 'old_model_at_0_5' in result:
    log("OLD model (test set, threshold 0.5):    " + json.dumps(result['old_model_at_0_5']))
log("DONE")
