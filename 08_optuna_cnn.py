"""
Strojenie hiperparametrów 1D CNN przez Optuna (multi-objective)

Odpowiada na uwagę D promotora: "Zrób Optuna hyperparameter tuning dla CNN".

1D CNN pracuje na SUROWEJ sekwencji okna: (window_size=32, n_seq_features=10).
Konwolucja biegnie po osi CZASU — filtr uczy się wzorców czasowych między kolejnymi pakietami (to potwierdza shuffle test: CNN traci więcej F1 po pomieszaniu kolejności niż MLP).

Optymalizacja dwukryterialna (TPE):
    cel 1: maksymalizacja F1 (macro) na walidacji
    cel 2: minimalizacja rozmiaru modelu (proxy INT8)

Przestrzeń hiperparametrów: liczba bloków Conv, liczba filtrów, rozmiar kernela, typ poolingu, dropout, rozmiar warstwy gęstej, learning rate.

Wejście (z preprocessing 01):
    outputs/X_train_seq.npy   (N, 32, 10)
    outputs/y_train.npy
    outputs/metadata_packet.json
Wyjście:
    outputs/optuna_cnn_study.db
    outputs/optuna_cnn_pareto.json
    outputs/optuna_cnn_best_params.json
    outputs/fig_optuna_cnn_pareto.png
    outputs/fig_optuna_cnn_importance.png

Użycie:
    python 08_optuna_cnn.py --trials 60
    python 08_optuna_cnn.py --trials 30
    python 08_optuna_cnn.py --trials 60 --resume
"""
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import argparse
import numpy as np

import optuna
from optuna.samplers import TPESampler

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

OUTPUT_DIR = "outputs"
RANDOM_SEED = 42

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Wczytanie danych sekwencyjnych
X = np.load(os.path.join(OUTPUT_DIR, "X_train_seq.npy")).astype(np.float32)
y = np.load(os.path.join(OUTPUT_DIR, "y_train.npy"))

with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
    META = json.load(f)
WINDOW    = META['window_size']     # 32
N_SEQFEAT = META['n_seq_features']      # 10
N_CLASSES = META['n_classes']       # 15

# X musi mieć kształt (N, WINDOW, N_SEQFEAT)
if X.ndim == 2:
    X = X.reshape(-1, WINDOW, N_SEQFEAT)

X_tr, X_val, y_tr, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
y_tr_oh  = keras.utils.to_categorical(y_tr,  N_CLASSES)
y_val_oh = keras.utils.to_categorical(y_val, N_CLASSES)

print(f"Strojenie 1D CNN: train={X_tr.shape[0]}, val={X_val.shape[0]}, "
      f"okno={WINDOW}x{N_SEQFEAT}, klasy={N_CLASSES}")


def build_model(trial):
    # Buduje 1D CNN wg hiperparametrów Optuna
    n_conv = trial.suggest_int("n_conv_blocks", 1, 3)
    dropout = trial.suggest_float("dropout", 0.0, 0.5, step=0.1)
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    pool = trial.suggest_categorical("pool", ["max", "avg"])
    dense = trial.suggest_categorical("dense_units", [16, 32, 64])

    model = keras.Sequential(name="CNN1D_optuna")
    model.add(keras.Input(shape=(WINDOW, N_SEQFEAT)))

    for i in range(n_conv):
        filters = trial.suggest_categorical(f"filters_l{i}", [8, 16, 32, 64])
        kernel  = trial.suggest_categorical(f"kernel_l{i}", [3, 5, 7])
        model.add(layers.Conv1D(filters, kernel, activation='relu', padding='same', name=f"conv_{i}"))
        # Pooling tylko gdy jeszcze zostaje długość do zmniejszenia
        if pool == "max":
            model.add(layers.MaxPooling1D(2, padding='same', name=f"pool_{i}"))
        else:
            model.add(layers.AveragePooling1D(2, padding='same', name=f"pool_{i}"))

    model.add(layers.GlobalAveragePooling1D(name="gap"))
    if dropout > 0:
        model.add(layers.Dropout(dropout, name="drop"))
    model.add(layers.Dense(dense, activation='relu', name="dense"))
    model.add(layers.Dense(N_CLASSES, activation='softmax', name="out"))

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def estimate_int8_kb(model):
    # Szacunek rozmiaru INT8 (~1 bajt/param + 15% narzutu)
    return model.count_params() * 1.0 * 1.15 / 1024.0


def objective(trial):
    keras.backend.clear_session()
    model = build_model(trial)
    batch = trial.suggest_categorical("batch_size", [128, 256, 512])

    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=0)
    model.fit(X_tr, y_tr_oh, validation_data=(X_val, y_val_oh), epochs=40, batch_size=batch, callbacks=[es], verbose=0)

    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)
    size_kb = estimate_int8_kb(model)

    trial.set_user_attr("n_params", int(model.count_params()))
    trial.set_user_attr("f1", float(f1))
    trial.set_user_attr("size_kb", float(size_kb))
    return f1, size_kb


def main(args):
    storage = f"sqlite:///{os.path.join(OUTPUT_DIR, 'optuna_cnn_study.db')}"
    study = optuna.create_study(
        study_name="cnn_multiobjective",
        storage=storage,
        directions=["maximize", "minimize"],
        sampler=TPESampler(seed=RANDOM_SEED),
        load_if_exists=args.resume,
    )

    print(f"\nUruchomienie {args.trials} prób Optuna (multi-objective TPE)")
    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    pareto = study.best_trials
    print(f"\nFRONT PARETO — {len(pareto)} niezdominowanych rozwiązań\n")
    print(f"{'trial':>6} {'F1':>8} {'rozmiar KB':>12} {'params':>8}")

    pareto_data = []
    for t in sorted(pareto, key=lambda x: x.values[1]):
        f1, size = t.values
        params = t.user_attrs.get("n_params", 0)
        print(f"{t.number:>6} {f1:>8.4f} {size:>12.2f} {params:>8}")
        pareto_data.append({"trial": t.number, "f1": float(f1), "size_kb": float(size), "n_params": int(params), "params": t.params,})

    with open(os.path.join(OUTPUT_DIR, "optuna_cnn_pareto.json"), "w") as f:
        json.dump(pareto_data, f, indent=2)

    good = [d for d in pareto_data if d["f1"] >= 0.98]
    if good:
        rec = min(good, key=lambda d: d["size_kb"])
        print(f"\nREKOMENDACJA (najmniejszy przy F1>=0.98):")
        print(f"  trial {rec['trial']}: F1={rec['f1']:.4f}, "
              f"{rec['size_kb']:.2f} KB, {rec['n_params']} params")
        with open(os.path.join(OUTPUT_DIR, "optuna_cnn_best_params.json"), "w") as f:
            json.dump(rec, f, indent=2)
    else:
        print("\nBrak prób z F1>=0.98 - zwiększyć liczbę prób lub epok.")

    try:
        import matplotlib.pyplot as plt
        all_f1   = [t.values[0] for t in study.trials if t.values]
        all_size = [t.values[1] for t in study.trials if t.values]
        par_f1   = [d["f1"] for d in pareto_data]
        par_size = [d["size_kb"] for d in pareto_data]

        plt.figure(figsize=(8, 6))
        plt.scatter(all_size, all_f1, c='lightgray', s=30, label='wszystkie próby')
        order = np.argsort(par_size)
        plt.plot(np.array(par_size)[order], np.array(par_f1)[order],
                 'o-', c='darkgreen', markersize=8, label='front Pareto')
        plt.xlabel("Szacowany rozmiar INT8 [KB]")
        plt.ylabel("F1 (macro) na walidacji")
        plt.title("Optuna 1D CNN - front Pareto (F1 vs rozmiar)")
        plt.legend(); plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "fig_optuna_cnn_pareto.png"), dpi=150)
        plt.close()
        print("\nfig_optuna_cnn_pareto.png")

        try:
            imp = optuna.importance.get_param_importances(
                study, target=lambda t: t.values[0])
            plt.figure(figsize=(8, 5))
            names = list(imp.keys())[::-1]
            vals  = list(imp.values())[::-1]
            plt.barh(names, vals, color='seagreen')
            plt.xlabel("Ważność dla F1")
            plt.title("Optuna 1D CNN - ważność hiperparametrów")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "fig_optuna_cnn_importance.png"), dpi=150)
            plt.close()
            print("fig_optuna_cnn_importance.png")
        except Exception as e:
            print(f"  (pominięto wykres ważności: {e})")
    except ImportError:
        print("  (matplotlib niedostępny — pomijam wykresy)")

    print("\nSTROJENIE 1D CNN ZAKOŃCZONE\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna tuning 1D CNN (multi-objective)")
    parser.add_argument('--trials', type=int, default=60)
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
