import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

OUTPUT_DIR = "outputs"
TITLE = "MLP (po strojeniu)"
CMAP = "Blues"

RANDOM_SEED = 42
EPOCHS = 50
VAL_SIZE = 0.15

# Hiperparametry z Optuny (front Pareto, próba 53)
HPARAMS = {
    "units": (32, 16),
    "batch_norm": True,
    "dropout": 0.0,
    "l2": 3.1183275611436786e-06,
    "lr": 0.000951356216190308,
    "batch_size": 256,
}

tf.config.experimental.enable_op_determinism()   # to samo ziarno = ten sam wynik
keras.utils.set_random_seed(RANDOM_SEED)

# 1. Wczytanie danych
print("\n\033[31m1. Wczytywanie danych (cechy statystyczne okien)\033[0m\n")

X_all = np.load(os.path.join(OUTPUT_DIR, "X_train_stats.npy")).astype(np.float32)
X_test = np.load(os.path.join(OUTPUT_DIR, "X_test_stats.npy")).astype(np.float32)
y_all = np.load(os.path.join(OUTPUT_DIR, "y_train.npy"))
y_test = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

with open(os.path.join(OUTPUT_DIR, "metadata_packet.json"), encoding="utf-8") as f:
    meta = json.load(f)

N_FEATURES = meta['n_stat_features']   # 20
N_CLASSES = meta['n_classes']          # 15
CLASS_NAMES = meta['class_names']
LABELS = list(range(N_CLASSES))

# Podział z zachowaniem proporcji klas
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all, test_size=VAL_SIZE, random_state=RANDOM_SEED, stratify=y_all)
y_train_oh = keras.utils.to_categorical(y_train, N_CLASSES)
y_val_oh = keras.utils.to_categorical(y_val, N_CLASSES)

print(f"Uczenie: {len(X_train):,}, walidacja: {len(X_val):,}, test: {len(X_test):,} okien x {N_FEATURES} cech")

# 2. Architektura (taka sama jak w 07_optuna_mlp.py)
print("\n\033[31m2. Budowa architektury MLP\033[0m\n")

def build_model(hp):
    model = keras.Sequential(name="mlp_tuned")
    model.add(keras.Input(shape=(N_FEATURES,)))
    for i, units in enumerate(hp["units"]):
        model.add(layers.Dense(units, activation='relu', kernel_regularizer=regularizers.l2(hp["l2"]), name=f"dense_{i+1}"))
        if hp["batch_norm"]:
            model.add(layers.BatchNormalization(name=f"bn_{i+1}"))
        if hp["dropout"] > 0:
            model.add(layers.Dropout(hp["dropout"], name=f"dropout_{i+1}"))
    model.add(layers.Dense(N_CLASSES, activation='softmax', name="output"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=hp["lr"]), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def evaluate(model, X, y):
    pred = np.argmax(model.predict(X, verbose=0), axis=1)
    return pred, accuracy_score(y, pred), f1_score(y, pred, labels=LABELS, average='macro', zero_division=0)

# 3. Trening
print("\n\033[31m3. Trening MLP\033[0m\n")

model = build_model(HPARAMS)
model.summary()
total_params = int(model.count_params())

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
]
history = model.fit(X_train, y_train_oh, validation_data=(X_val, y_val_oh), epochs=EPOCHS,
                    batch_size=HPARAMS["batch_size"], callbacks=callbacks, verbose=1)

epochs_trained = len(history.history['loss'])
best_epoch = int(np.argmin(history.history['val_loss'])) + 1

# 4. Ewaluacja
print("\n\033[31m4. Ewaluacja na zbiorze testowym\033[0m\n")

_, _, val_f1 = evaluate(model, X_val, y_val)
y_pred, acc, f1_mac = evaluate(model, X_test, y_test)

model.save(os.path.join(OUTPUT_DIR, "mlp_model.keras"))
# konwersja tylko po to, żeby podać rozmiar pliku; pliki .tflite tworzy 05_quantization_pruning.py
tflite = tf.lite.TFLiteConverter.from_keras_model(model).convert()
size_kb = len(tflite) / 1024

print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, labels=LABELS, zero_division=0))
print(f"F1 na walidacji: {val_f1:.4f}")
print(f"Test: accuracy {acc*100:.2f}%, F1 {f1_mac:.4f}")
print(f"Parametry: {total_params:,}, plik .tflite float32: {size_kb:.1f} KB")
print(f"Epoki: {epochs_trained}, najlepsza: {best_epoch}")

# 5. Wykresy
h = history.history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, key, name in ((axes[0], 'loss', 'strata'), (axes[1], 'accuracy', 'accuracy')):
    ax.plot(h[key], label='trening')
    ax.plot(h['val_' + key], label='walidacja')
    ax.set_title(f"{TITLE} - {name}"); ax.set_xlabel("Epoka"); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_mlp_learning_curves.png"), dpi=150)
plt.close()

cm = confusion_matrix(y_test, y_pred, labels=LABELS)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
plt.figure(figsize=(12, 10))
sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap=CMAP, xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f"{TITLE} - macierz pomyłek (%)"); plt.xlabel("Klasa przewidziana"); plt.ylabel("Klasa rzeczywista")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_mlp_confusion_matrix.png"), dpi=150)
plt.close()

# 6. Zapis
with open(os.path.join(OUTPUT_DIR, "mlp_history.json"), 'w') as f:
    json.dump({k: [float(v) for v in vals] for k, vals in h.items()}, f, indent=2)
with open(os.path.join(OUTPUT_DIR, "mlp_results.json"), 'w', encoding="utf-8") as f:
    json.dump({
        'model': 'MLP', 'optuna_trial': 53, 'hparams': HPARAMS, 'seed': RANDOM_SEED,
        'total_params': total_params, 'size_tflite_float32_kb': round(size_kb, 2),
        'val_f1': float(val_f1), 'accuracy': float(acc), 'f1_macro': float(f1_mac),
        'epochs_trained': epochs_trained, 'best_epoch': best_epoch,
        'confusion_matrix': cm.tolist(),
    }, f, indent=2, ensure_ascii=False)

print(f"\nZapisano w {OUTPUT_DIR}: mlp_model.keras, mlp_history.json, mlp_results.json")
