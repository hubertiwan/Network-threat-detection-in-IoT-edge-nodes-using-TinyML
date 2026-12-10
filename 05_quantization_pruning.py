"""
Kwantyzacja PTQ + Pruning

Kwantyzuje MLP (cechy statystyczne) i CNN (sekwencje pakietów).
Pruning tylko MLP.

Wejście: mlp_model.keras, cnn1d_model.keras + dane testowe
Wyjście: pliki .tflite, compression_results.json
"""
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
import tensorflow as tf
from tensorflow import keras

OUTPUT_DIR = "outputs"
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# 1. Wczytanie danych
print("\n\033[31m1. Wczytywanie danych\033[0m\n")

X_train_stats = np.load(os.path.join(OUTPUT_DIR, "X_train_stats.npy")).astype(np.float32)
X_test_stats = np.load(os.path.join(OUTPUT_DIR, "X_test_stats.npy")).astype(np.float32)
X_train_seq = np.load(os.path.join(OUTPUT_DIR, "X_train_seq.npy")).astype(np.float32)
X_test_seq = np.load(os.path.join(OUTPUT_DIR, "X_test_seq.npy")).astype(np.float32)
y_test = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
    meta = json.load(f)

# Dane kalibracyjne (podzbiór treningu)
CALIB_SIZE = min(2000, len(X_train_stats))
calib_idx = np.random.choice(len(X_train_stats), CALIB_SIZE, replace=False)
X_calib_stats = X_train_stats[calib_idx]
X_calib_seq = X_train_seq[calib_idx]

print(f"Dane kalibracyjne: {CALIB_SIZE} próbek")
print(f"Test: {len(y_test)} próbek, {meta['n_classes']} klas")

# 2. Funkcje pomocnicze

def evaluate_tflite(interpreter, X_data, y_data, name=""):
    # Ewaluuje model TFLite - obsługuje float32, float16, int8
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    preds = []
    for i in range(len(X_data)):
        x = X_data[i:i+1]
        if inp['dtype'] == np.int8:
            s, z = inp['quantization']
            x = (x / s + z).astype(np.int8) if s != 0 else x.astype(np.int8)
        elif inp['dtype'] == np.float16:
            x = x.astype(np.float16)
        else:
            x = x.astype(np.float32)
        interpreter.set_tensor(inp['index'], x)
        interpreter.invoke()
        o = interpreter.get_tensor(out['index'])
        if out['dtype'] == np.int8:
            s, z = out['quantization']
            o = (o.astype(np.float32) - z) * s
        preds.append(np.argmax(o))
    y_pred = np.array(preds)
    acc = accuracy_score(y_data, y_pred)
    f1 = f1_score(y_data, y_pred, average='macro', zero_division=0)
    print(f"  [{name:20s}] Acc: {acc*100:.2f}% | F1: {f1:.4f}")
    return {'accuracy': float(acc), 'f1_macro': float(f1)}


def quantize_model(keras_model, name, X_calib, X_test_data, y_test_data):
    # Kwantyzuje model w 4 wariantach
    results = {}
    print(f"\nKwantyzacja: {name}\n")

    # float32
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tfl = conv.convert()
    path = os.path.join(OUTPUT_DIR, f"{name}_float32.tflite")
    with open(path, 'wb') as f: f.write(tfl)
    sz = os.path.getsize(path) / 1024
    print(f"\n[float32] {sz:.1f} KB")
    interp = tf.lite.Interpreter(model_path=path); interp.allocate_tensors()
    r = evaluate_tflite(interp, X_test_data, y_test_data, "float32")
    results['float32'] = {**r, 'size_kb': sz}

    # float16
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    path = os.path.join(OUTPUT_DIR, f"{name}_fp16.tflite")
    with open(path, 'wb') as f: f.write(tfl)
    sz = os.path.getsize(path) / 1024
    print(f"\n[float16] {sz:.1f} KB (redukcja: {(1-sz/results['float32']['size_kb'])*100:.0f}%)")
    interp = tf.lite.Interpreter(model_path=path); interp.allocate_tensors()
    r = evaluate_tflite(interp, X_test_data, y_test_data, "float16")
    results['float16'] = {**r, 'size_kb': sz}

    # int8 dynamic
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    tfl = conv.convert()
    path = os.path.join(OUTPUT_DIR, f"{name}_int8_dynamic.tflite")
    with open(path, 'wb') as f: f.write(tfl)
    sz = os.path.getsize(path) / 1024
    print(f"\n[int8 dynamic] {sz:.1f} KB (redukcja: {(1-sz/results['float32']['size_kb'])*100:.0f}%)")
    interp = tf.lite.Interpreter(model_path=path); interp.allocate_tensors()
    r = evaluate_tflite(interp, X_test_data, y_test_data, "int8_dynamic")
    results['int8_dynamic'] = {**r, 'size_kb': sz}

    # int8 full
    def rep_dataset():
        for i in range(0, len(X_calib), 1):
            yield [X_calib[i:i+1].astype(np.float32)]
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    try:
        tfl = conv.convert()
        path = os.path.join(OUTPUT_DIR, f"{name}_int8_full.tflite")
        with open(path, 'wb') as f: f.write(tfl)
        sz = os.path.getsize(path) / 1024
        print(f"\n[int8 full] {sz:.1f} KB (redukcja: {(1-sz/results['float32']['size_kb'])*100:.0f}%)")
        interp = tf.lite.Interpreter(model_path=path); interp.allocate_tensors()
        r = evaluate_tflite(interp, X_test_data, y_test_data, "int8_full")
        results['int8_full'] = {**r, 'size_kb': sz}
    except Exception as e:
        print(f"\n[int8 full] BŁĄD: {e}")
        results['int8_full'] = {'accuracy': 0, 'f1_macro': 0, 'size_kb': 0}

    return results

# 3. Kwantyzacja MLP
print("\n\033[31m3. Kwantyzacja modeli\033[0m\n")

all_results = {}

mlp_path = os.path.join(OUTPUT_DIR, "mlp_model.keras")
if os.path.exists(mlp_path):
    mlp = keras.models.load_model(mlp_path)
    all_results['MLP'] = quantize_model(mlp, 'MLP', X_calib_stats, X_test_stats, y_test)

cnn_path = os.path.join(OUTPUT_DIR, "cnn1d_model.keras")
if os.path.exists(cnn_path):
    cnn = keras.models.load_model(cnn_path)
    all_results['1D_CNN'] = quantize_model(cnn, '1D_CNN', X_calib_seq, X_test_seq, y_test)

# 4. Pruning MLP
print("\n\033[31m4. Pruning MLP\033[0m\n")

pruning_results = {}
if os.path.exists(mlp_path):
    mlp = keras.models.load_model(mlp_path)
    y_pred_base = np.argmax(mlp.predict(X_test_stats, verbose=0), axis=1)
    acc_base = accuracy_score(y_test, y_pred_base)
    f1_base  = f1_score(y_test, y_pred_base, average='macro', zero_division=0)
    pruning_results['MLP'] = {'baseline': {'accuracy': float(acc_base), 'f1_macro': float(f1_base)}}
    print(f"Baseline: Acc={acc_base*100:.2f}%, F1={f1_base:.4f}")

    for sparsity in [0.50, 0.70, 0.90]:
        print(f"\n  Pruning {sparsity*100:.0f}%...")
        pruned = keras.models.clone_model(mlp)
        pruned.set_weights(mlp.get_weights())
        total_w = zeroed_w = 0
        for layer in pruned.layers:
            ws = layer.get_weights()
            if not ws: continue
            new_ws = []
            for w in ws:
                if w.ndim >= 2:
                    thresh = np.percentile(np.abs(w), sparsity * 100)
                    mask = np.abs(w) >= thresh
                    new_ws.append(w * mask)
                    total_w += w.size; zeroed_w += w.size - mask.sum()
                else:
                    new_ws.append(w)
            layer.set_weights(new_ws)
        print(f"  Rzadkość: {zeroed_w/total_w*100:.1f}%")

        y_pred_p = np.argmax(pruned.predict(X_test_stats, verbose=0), axis=1)
        acc_p = accuracy_score(y_test, y_pred_p)
        f1_p = f1_score(y_test, y_pred_p, average='macro', zero_division=0)
        print(f"  Acc: {acc_p*100:.2f}%, F1: {f1_p:.4f}, delta_acc: {(acc_base-acc_p)*100:+.2f}pp")

        conv = tf.lite.TFLiteConverter.from_keras_model(pruned)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        tfl = conv.convert()
        p = os.path.join(OUTPUT_DIR, f"MLP_pruned_{int(sparsity*100)}.tflite")
        with open(p, 'wb') as f: f.write(tfl)

        pruning_results['MLP'][f'sparsity_{int(sparsity*100)}pct'] = {'accuracy': float(acc_p), 'f1_macro': float(f1_p), 'size_kb': os.path.getsize(p)/1024, 'sparsity': sparsity,}

# 5. Zapis
combined = {'quantization': all_results, 'pruning': pruning_results}
with open(os.path.join(OUTPUT_DIR, "compression_results.json"), 'w') as f:
    json.dump(combined, f, indent=2)

print("\n\033[31mPodsumowanie\033[0m\n")
for model_name, qr in all_results.items():
    print(f"\n{model_name}:")
    for variant, r in qr.items():
        print(f"  {variant:<15}: {r['accuracy']*100:6.2f}% acc | {r['f1_macro']:.4f} F1 | {r['size_kb']:6.1f} KB")

print(f"\nWyniki: {OUTPUT_DIR}/compression_results.json")
