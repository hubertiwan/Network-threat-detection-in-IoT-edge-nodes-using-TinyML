"""
CatBoost na cechach statystycznych sliding window

Wejście: X_train_stats.npy (N, 20) — identyczne cechy co MLP
Wyjście: catboost_*.cbm, catboost_all_results.json, wykresy
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report

try:
    from catboost import CatBoostClassifier
except ImportError:
    print("BŁĄD: pip install catboost")
    raise

OUTPUT_DIR = "outputs"
RANDOM_SEED = 42

# 1. Wczytanie danych
print("\n\033[31m1. Wczytywanie danych (cechy statystyczne sliding window)\033[0m\n")

X_train = np.load(os.path.join(OUTPUT_DIR, "X_train_stats.npy")).astype(np.float32)
X_test  = np.load(os.path.join(OUTPUT_DIR, "X_test_stats.npy")).astype(np.float32)
y_train = np.load(os.path.join(OUTPUT_DIR, "y_train.npy"))
y_test  = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
    meta = json.load(f)

CLASS_NAMES = meta['class_names']
FEAT_NAMES  = meta['stat_feature_names']

print(f"Train: {X_train.shape[0]:,} × {X_train.shape[1]} cech")
print(f"Test:  {X_test.shape[0]:,}")
print(f"Klasy: {len(CLASS_NAMES)}")

# 2. Warianty modelu
VARIANTS = {
    'catboost_large': {
        'iterations': 1000, 'depth': 6,
        'learning_rate': 0.1, 'l2_leaf_reg': 3.0,
        'description': 'Pełna skuteczność, zdecydowanie za duży dla TinyML'
    },
    'catboost_medium': {
        'iterations': 200, 'depth': 5,
        'learning_rate': 0.1, 'l2_leaf_reg': 3.0,
        'description': 'Kompromis'
    },
    'catboost_tiny': {
        'iterations': 50, 'depth': 4,
        'learning_rate': 0.3, 'l2_leaf_reg': 5.0,
        'description': 'Docelowy na TinyML'
    },
}

all_results = {}

# 3. Trening
print("\n\033[31m3. Trening wariantów CatBoost\033[0m\n")

split_idx = int(len(X_train) * 0.85)
X_tr, X_val = X_train[:split_idx], X_train[split_idx:]
y_tr, y_val = y_train[:split_idx], y_train[split_idx:]

for name, cfg in VARIANTS.items():
    print(f"\n{'─'*70}")
    print(f"Wariant: {name} — {cfg['description']}")
    print(f"Drzewa: {cfg['iterations']}, Głębokość: {cfg['depth']}")

    model = CatBoostClassifier(
        iterations=cfg['iterations'], depth=cfg['depth'],
        learning_rate=cfg['learning_rate'], l2_leaf_reg=cfg['l2_leaf_reg'],
        loss_function='MultiClass', eval_metric='Accuracy',
        random_seed=RANDOM_SEED, verbose=100,
        early_stopping_rounds=30, use_best_model=True,
        task_type='CPU', thread_count=-1,
    )
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), plot=False)

    y_pred = model.predict(X_test).flatten().astype(int)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='macro', zero_division=0)

    print(f"\nAccuracy: {acc*100:.2f}%, F1: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, labels=list(range(len(CLASS_NAMES))), zero_division=0))

    model_path = os.path.join(OUTPUT_DIR, f"{name}.cbm")
    model.save_model(model_path)
    size_kb = os.path.getsize(model_path) / 1024
    print(f"Rozmiar: {size_kb:.1f} KB {'za duży' if size_kb > 520 else 'ok'}")

    # Ważność cech
    fi = model.get_feature_importance()
    top_idx = np.argsort(fi)[-15:][::-1]
    plt.figure(figsize=(10, 5))
    plt.barh([FEAT_NAMES[i] for i in top_idx[::-1]], fi[top_idx[::-1]], color='steelblue')
    plt.xlabel("Ważność"); plt.title(f"{name} — Top 15 cech")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"fig_{name}_importance.png"), dpi=150)
    plt.close()

    all_results[name] = {
        'accuracy': float(acc), 'f1_macro': float(f1),
        'model_size_kb': float(size_kb),
        'iterations': cfg['iterations'], 'depth': cfg['depth'],
        'description': cfg['description'],
    }

# 4. Porównanie
print("\n\033[31m4. Porównanie wariantów\033[0m\n")
print(f"\n{'Wariant':<22} {'Accuracy':>10} {'F1':>8} {'Rozmiar':>10}")
print("─" * 55)
for n, r in all_results.items():
    print(f"{n:<22} {r['accuracy']*100:>9.2f}% {r['f1_macro']:>7.4f} {r['model_size_kb']:>8.1f} KB")

with open(os.path.join(OUTPUT_DIR, "catboost_all_results.json"), 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n\033[31mWyniki: {OUTPUT_DIR}/catboost_all_results.json\033[0m")
