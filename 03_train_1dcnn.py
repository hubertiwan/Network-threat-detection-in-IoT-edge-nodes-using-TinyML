"""
Trening 1D CNN na sekwencji pakietów (sliding window)

Wejście: X_train_seq.npy (N, 32, 10) — 32 pakiety x 10 cech per pakiet
    Kernel Conv1D przesuwa się po osi CZASU (32 pakietów), widząc 10 cech każdego pakietu jednocześnie.

Architektura (trial 45 z frontu Pareto):
    Conv1D(8, k=3) -> GlobalAveragePooling -> Dense(16) -> 15 klas (softmax)
    F1 = 0.9891, 0.73 KB, 647 parametrów

Wyjście: cnn1d_model.keras, cnn1d_results.json, wykresy
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

OUTPUT_DIR = "outputs"
RANDOM_SEED = 42
EPOCHS = 50

# Hiperparametry (Pareto, trial 45)
HPARAMS = {
    "n_conv_blocks": 1,
    "filters": (8,),
    "kernels": (3,),
    "pool": "avg",
    "dense_units": 16,
    "dropout": 0.0,
    "lr": 0.0036919748837309515,
    "batch_size": 256,
}
BATCH_SIZE = HPARAMS["batch_size"]
LEARNING_RATE = HPARAMS["lr"]

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# 1. Wczytanie danych
print("\n\033[31m1. Wczytywanie danych (sekwencje pakietów)\033[0m\n")

X_train = np.load(os.path.join(OUTPUT_DIR, "X_train_seq.npy")).astype(np.float32)
X_test  = np.load(os.path.join(OUTPUT_DIR, "X_test_seq.npy")).astype(np.float32)
y_train = np.load(os.path.join(OUTPUT_DIR, "y_train.npy"))
y_test  = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
    meta = json.load(f)

WINDOW_SIZE = meta['window_size']       # 32 pakietów
N_SEQ_FEATS = meta['n_seq_features']    # 10 cech per pakiet
N_CLASSES = meta['n_classes']          # 15
CLASS_NAMES = meta['class_names']

print(f"Train: {X_train.shape} → {X_train.shape[0]:,} okien × ({WINDOW_SIZE} pakietów × {N_SEQ_FEATS} cech)")
print(f"Test:  {X_test.shape}")
print(f"Klasy: {N_CLASSES}")

y_train_oh = keras.utils.to_categorical(y_train, N_CLASSES)
y_test_oh  = keras.utils.to_categorical(y_test,  N_CLASSES)

# 2. Architektura 1D CNN
print("\n\033[31m2. Budowa architektury 1D CNN (kernel po osi czasu)\033[0m\n")

def build_1dcnn(window_size, n_features, n_classes, hp):
    """
    Conv1D przesuwa się po 32 pakietach (oś czasu).
    Kernel rozmiaru 3 widzi 3 kolejne pakiety x 10 cech = wzorzec czasowy.
    """
    inputs = keras.Input(shape=(window_size, n_features), name="input")
    x = inputs

    for i in range(hp["n_conv_blocks"]):
        x = layers.Conv1D(hp["filters"][i], kernel_size=hp["kernels"][i], padding='same', activation='relu', name=f"conv{i+1}")(x)

    if hp["pool"] == "avg":
        x = layers.GlobalAveragePooling1D(name="gap")(x)
    else:
        x = layers.GlobalMaxPooling1D(name="gmp")(x)

    x = layers.Dense(hp["dense_units"], activation='relu', name="dense1")(x)
    if hp["dropout"] > 0:
        x = layers.Dropout(hp["dropout"], name="drop")(x)
    outputs = layers.Dense(n_classes, activation='softmax', name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="1D_CNN_temporal")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=hp["lr"]), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_1dcnn(WINDOW_SIZE, N_SEQ_FEATS, N_CLASSES, HPARAMS)
model.summary()
total_params = model.count_params()
print(f"\nParametry: {total_params:,}")
print(f"Rozmiar float32: {total_params * 4 / 1024:.2f} KB")

# 3. Trening
print("\n\033[31m3. Trening 1D CNN\033[0m\n")

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
]

history = model.fit(X_train, y_train_oh, validation_split=0.15, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=1)

# 4. Ewaluacja
print("\n\033[31m4. Ewaluacja na zbiorze testowym\033[0m\n")

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
acc = accuracy_score(y_test, y_pred)
f1_mac = f1_score(y_test, y_pred, average='macro', zero_division=0)

print(f"\nAccuracy:   {acc:.4f} ({acc*100:.2f}%)")
print(f"F1 (macro): {f1_mac:.4f}")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, labels=list(range(N_CLASSES)), zero_division=0))

# 5. Wizualizacje
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'], label='trening')
axes[0].plot(history.history['val_loss'], label='walidacja')
axes[0].set_title("1D CNN – Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(history.history['accuracy'], label='trening')
axes[1].plot(history.history['val_accuracy'], label='walidacja')
axes[1].set_title("1D CNN – Accuracy"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_cnn1d_learning_curves.png"), dpi=150)
plt.close()

cm = confusion_matrix(y_test, y_pred)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
plt.figure(figsize=(12, 10))
import seaborn as sns
sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='Greens', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("1D CNN – Macierz pomyłek (%)"); plt.xlabel("Przewidziana"); plt.ylabel("Rzeczywista")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_cnn1d_confusion_matrix.png"), dpi=150)
plt.close()

# 6. Zapis
model.save(os.path.join(OUTPUT_DIR, "cnn1d_model.keras"))
with open(os.path.join(OUTPUT_DIR, "cnn1d_history.json"), 'w') as f:
    json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
with open(os.path.join(OUTPUT_DIR, "cnn1d_results.json"), 'w') as f:
    json.dump({'model': '1D_CNN', 'accuracy': float(acc), 'f1_macro': float(f1_mac), 'total_params': total_params, 'window_size': WINDOW_SIZE, 'n_seq_features': N_SEQ_FEATS, 'hparams': {k: (list(v) if isinstance(v, tuple) else v) for k, v in HPARAMS.items()}, 'epochs_trained': len(history.history['loss'])}, f, indent=2)

print(f"\nModel: {OUTPUT_DIR}/cnn1d_model.keras")
print(f"Accuracy: {acc*100:.2f}%, F1: {f1_mac:.4f}, Parametry: {total_params:,}")