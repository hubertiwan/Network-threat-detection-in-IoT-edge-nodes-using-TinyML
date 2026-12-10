"""
Trening 1D CNN na sekwencji pakietów (sliding window)
Wejście: X_train_seq.npy (N, 32, 10) — 32 pakiety x 10 cech per pakiet
         Kernel Conv1D przesuwa się po osi CZASU (32 pakietów),
         widząc 10 cech każdego pakietu jednocześnie.

Architektura (trial 45 z frontu Pareto):
    Conv1D(8, k=3) → GlobalAveragePooling → Dense(16) → 15 klas (softmax)
    F1 = 0.9891, 0.73 KB, 647 parametrów

Wyjście: cnn1d_model.keras, cnn1d_results.json, wykresy
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

OUTPUT_DIR = "outputs"
TAG = "cnn1d_baseline"
RANDOM_SEED = 42
EPOCHS = 50

# Hiperparametry bazowe (przed strojeniem)
HPARAMS = {
    "filters": (32, 64),
    "kernels": (3, 3),
    "batchnorm": True,
    "maxpool_after_first": 2,
    "dropout_conv": 0.2,
    "pool": "avg",
    "dense_units": 64,
    "dropout_dense": 0.3,
    "lr": 1e-3,          # domyślny Adam
    "batch_size": 128,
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
N_CLASSES = meta['n_classes']           # 15
CLASS_NAMES = meta['class_names']

print(f"Train: {X_train.shape} → {X_train.shape[0]:,} okien × ({WINDOW_SIZE} pakietów × {N_SEQ_FEATS} cech)")
print(f"Test:  {X_test.shape}")
print(f"Klasy: {N_CLASSES}")

y_train_oh = keras.utils.to_categorical(y_train, N_CLASSES)
y_test_oh  = keras.utils.to_categorical(y_test,  N_CLASSES)

# 2. Architektura bazowa 1D CNN
print("\n\033[31m2. Budowa bazowej architektury 1D CNN (przed strojeniem)\033[0m\n")

def build_1dcnn_baseline(window_size, n_features, n_classes, hp):
    inputs = keras.Input(shape=(window_size, n_features), name="input")

    # Blok 1
    x = layers.Conv1D(hp["filters"][0], kernel_size=hp["kernels"][0], padding='same', activation='relu', name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling1D(hp["maxpool_after_first"], name="pool1")(x)
    x = layers.Dropout(hp["dropout_conv"], name="drop1")(x)

    # Blok 2
    x = layers.Conv1D(hp["filters"][1], kernel_size=hp["kernels"][1], padding='same', activation='relu', name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.GlobalAveragePooling1D(name="gap")(x)

    # Klasyfikator
    x = layers.Dense(hp["dense_units"], activation='relu', name="dense1")(x)
    x = layers.Dropout(hp["dropout_dense"], name="drop2")(x)
    outputs = layers.Dense(n_classes, activation='softmax', name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="1D_CNN_baseline")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=hp["lr"]), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_1dcnn_baseline(WINDOW_SIZE, N_SEQ_FEATS, N_CLASSES, HPARAMS)
model.summary()
total_params = model.count_params()
trainable_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))
non_trainable_params = total_params - trainable_params
print(f"\nParametry łącznie:      {total_params:,}")
print(f"  trenowalne:           {trainable_params:,}")
print(f"  nietrenowalne (BN):   {non_trainable_params:,}")
print(f"Rozmiar float32:        {total_params * 4 / 1024:.2f} KB")

# 3. Trening
print("\n\033[31m3. Trening 1D CNN (bazowy)\033[0m\n")

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
]

history = model.fit(X_train, y_train_oh, validation_split=0.15, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=1)

epochs_trained = len(history.history['loss'])
best_epoch = int(np.argmin(history.history['val_loss'])) + 1
print(f"\nEpoki: {epochs_trained}, najlepsza epoka (min val_loss): {best_epoch}")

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
axes[0].set_title("1D CNN (bazowy) – Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(history.history['accuracy'], label='trening')
axes[1].plot(history.history['val_accuracy'], label='walidacja')
axes[1].set_title("1D CNN (bazowy) – Accuracy"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f"fig_{TAG}_learning_curves.png"), dpi=150)
plt.close()

cm = confusion_matrix(y_test, y_pred, labels=list(range(N_CLASSES)))
cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
plt.figure(figsize=(12, 10))
sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='Greens', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("1D CNN (bazowy) – Macierz pomyłek (%)"); plt.xlabel("Przewidziana"); plt.ylabel("Rzeczywista")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f"fig_{TAG}_confusion_matrix.png"), dpi=150)
plt.close()

# 6. Zapis
model.save(os.path.join(OUTPUT_DIR, f"{TAG}_model.keras"))
with open(os.path.join(OUTPUT_DIR, f"{TAG}_history.json"), 'w') as f:
    json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
with open(os.path.join(OUTPUT_DIR, f"{TAG}_results.json"), 'w') as f:
    json.dump({
        'model': '1D_CNN_baseline',
        'accuracy': float(acc),
        'f1_macro': float(f1_mac),
        'total_params': int(total_params),
        'trainable_params': trainable_params,
        'non_trainable_params': int(non_trainable_params),
        'size_float32_kb': round(total_params * 4 / 1024, 2),
        'window_size': WINDOW_SIZE,
        'n_seq_features': N_SEQ_FEATS,
        'hparams': {k: (list(v) if isinstance(v, tuple) else v) for k, v in HPARAMS.items()},
        'epochs_trained': epochs_trained,
        'best_epoch': best_epoch,
    }, f, indent=2)

print(f"\nModel: {OUTPUT_DIR}/{TAG}_model.keras")
print(f"Accuracy: {acc*100:.2f}%, F1: {f1_mac:.4f}, Parametry: {total_params:,}")