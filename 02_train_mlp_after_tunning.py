"""
Trening MLP na cechach statystycznych sliding window

Wejście: X_train_stats.npy (N, 20) — 20 cech statystycznych per okno 32 pakietów
Wyjście: mlp_model.keras, mlp_results.json, wykresy

Architektura (trial 55 z frontu Pareto): 20 → 16 → 15 klas (softmax)
Hiperparametry wybrane optymalizacją wielokryterialną (F1 vs rozmiar modelu): F1 = 0.9826, 0.66 KB, 591 parametrów
"""
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, f1_score)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

OUTPUT_DIR = "outputs"
RANDOM_SEED = 42
EPOCHS = 50

# Hiperparametry (Pareto, trial 55)
HPARAMS = {
    "n_layers": 1,
    "units": (16,),
    "dropout": 0.4,
    "lr": 0.0025002736842370085,
    "l2": 2.2296252754569833e-06,
    "batch_norm": False,
    "batch_size": 128,
}
BATCH_SIZE = HPARAMS["batch_size"]
LEARNING_RATE = HPARAMS["lr"]

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# 1. Wczytanie danych
print("\n\033[31m1. Wczytywanie danych (cechy statystyczne sliding window)\033[0m\n")

X_train = np.load(os.path.join(OUTPUT_DIR, "X_train_stats.npy")).astype(np.float32)
X_test  = np.load(os.path.join(OUTPUT_DIR, "X_test_stats.npy")).astype(np.float32)
y_train = np.load(os.path.join(OUTPUT_DIR, "y_train.npy"))
y_test  = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
    meta = json.load(f)

N_FEATURES = meta['n_stat_features']   # 20
N_CLASSES = meta['n_classes']          # 15
CLASS_NAMES = meta['class_names']

print(f"Train: {X_train.shape[0]:,} okien × {N_FEATURES} cech")
print(f"Test: {X_test.shape[0]:,} okien × {N_FEATURES} cech")
print(f"Klasy: {N_CLASSES} -> {CLASS_NAMES}")

y_train_oh = keras.utils.to_categorical(y_train, N_CLASSES)
y_test_oh  = keras.utils.to_categorical(y_test,  N_CLASSES)

# 2. Architektura MLP
print("\n\033[31m2. Budowa architektury MLP\033[0m\n")

def build_mlp(n_features, n_classes, hp):
    model = keras.Sequential(name="MLP_packet_stats")
    model.add(keras.Input(shape=(n_features,)))

    for i, units in enumerate(hp["units"]):
        model.add(layers.Dense(units, activation='relu',kernel_regularizer=regularizers.l2(hp["l2"]), name=f"dense_{i+1}"))
        if hp["batch_norm"]:
            model.add(layers.BatchNormalization(name=f"bn_{i+1}"))
        if hp["dropout"] > 0:
            model.add(layers.Dropout(hp["dropout"], name=f"dropout_{i+1}"))

    model.add(layers.Dense(n_classes, activation='softmax', name="output"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=hp["lr"]),loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_mlp(N_FEATURES, N_CLASSES, HPARAMS)
model.summary()
total_params = model.count_params()
print(f"\nParametry: {total_params:,}")
print(f"Rozmiar float32: {total_params * 4 / 1024:.2f} KB")

# 3. Trening
print("\n\033[31m3. Trening MLP\033[0m\n")

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
]

history = model.fit(X_train, y_train_oh, validation_split=0.15, epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=1)

# 4. Ewaluacja
print("\n\033[31m4. Ewaluacja na zbiorze testowym\033[0m\n")

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
acc    = accuracy_score(y_test, y_pred)
f1_mac = f1_score(y_test, y_pred, average='macro', zero_division=0)

print(f"\nAccuracy:   {acc:.4f} ({acc*100:.2f}%)")
print(f"F1 (macro): {f1_mac:.4f}")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, labels=list(range(N_CLASSES)), zero_division=0))

# 5. Wizualizacje
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'], label='trening')
axes[0].plot(history.history['val_loss'], label='walidacja')
axes[0].set_title("MLP – Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(history.history['accuracy'], label='trening')
axes[1].plot(history.history['val_accuracy'], label='walidacja')
axes[1].set_title("MLP – Accuracy"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_mlp_learning_curves.png"), dpi=150)
plt.close()

cm = confusion_matrix(y_test, y_pred)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
plt.figure(figsize=(12, 10))
import seaborn as sns
sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("MLP – Macierz pomyłek (%)"); plt.xlabel("Przewidziana"); plt.ylabel("Rzeczywista")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_mlp_confusion_matrix.png"), dpi=150)
plt.close()

# 6. Zapis
model.save(os.path.join(OUTPUT_DIR, "mlp_model.keras"))
with open(os.path.join(OUTPUT_DIR, "mlp_history.json"), 'w') as f:
    json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
with open(os.path.join(OUTPUT_DIR, "mlp_results.json"), 'w') as f:
    json.dump({'model': 'MLP', 'accuracy': float(acc), 'f1_macro': float(f1_mac), 'total_params': total_params, 'n_features': N_FEATURES, 'hparams': {k: (list(v) if isinstance(v, tuple) else v) for k, v in HPARAMS.items()}, 'epochs_trained': len(history.history['loss'])}, f, indent=2)

print(f"\nModel: {OUTPUT_DIR}/mlp_model.keras")
print(f"Accuracy: {acc*100:.2f}%, F1: {f1_mac:.4f}, Parametry: {total_params:,}")