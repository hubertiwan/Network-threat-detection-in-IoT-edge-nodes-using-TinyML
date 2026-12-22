"""
Strojenie hiperparametrów MLP Optuna

Optymalizacja dwukryterialna (multi-objective, sampler TPE):
    cel 1: Maksymalizacja F1 (macro) na zbiorze walidacyjnym
    cel 2: Maksymalizacja rozmiaru modelu (liczba parametrów -> proxy rozmiaru INT8)

Wynik: front Pareto - zbiór modeli, z których żadnego nie da się poprawić na jednym kryterium bez pogorszenia drugiego.
Z frontu wybieram 2-3 reprezentatywne architektury do dalszej kwantyzacji.

Na ESP32 liczy się i dokładność, i rozmiar. Model o F1=0.995 i 200 KB jest gorszy niż F1=0.991 i 17 KB. Optuna sama znajduje ten kompromis.

Wejście (z preprocessing 01):
    outputs/X_train_stats.npy  (N, 20)
    outputs/y_train.npy
    outputs/metadata_packet.json
Wyjście:
    outputs/optuna_mlp_study.db 
    outputs/optuna_mlp_pareto.json 
    outputs/optuna_mlp_best_params.json
    outputs/fig_optuna_mlp_pareto.png 
    outputs/fig_optuna_mlp_importance.png

Użycie:
    python 07_optuna_mlp.py --trials 60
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

# Wczytanie danych (raz, globalnie - Optuna wywoła objective wiele razy)
X = np.load(os.path.join(OUTPUT_DIR, "X_train_stats.npy")).astype(np.float32)
y = np.load(os.path.join(OUTPUT_DIR, "y_train.npy"))

with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
    META = json.load(f)
N_FEATURES = META['n_stat_features']   # 20
N_CLASSES  = META['n_classes']  # 15

# Wewnętrzny podział train/val do strojenia (test zostawiamy nietknięty!)
X_tr, X_val, y_tr, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)
y_tr_oh  = keras.utils.to_categorical(y_tr,  N_CLASSES)
y_val_oh = keras.utils.to_categorical(y_val, N_CLASSES)

print(f"Strojenie MLP: train={X_tr.shape[0]}, val={X_val.shape[0]}, "
      f"cechy={N_FEATURES}, klasy={N_CLASSES}")


def build_model(trial):
    # Buduje MLP wg hiperparametrów wylosowanych przez Optuna
    n_layers = trial.suggest_int("n_layers", 1, 4)
    dropout = trial.suggest_float("dropout", 0.0, 0.5, step=0.1)
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    l2 = trial.suggest_float("l2", 1e-6, 1e-3, log=True)
    use_bn = trial.suggest_categorical("batch_norm", [True, False])

    model = keras.Sequential(name="MLP_optuna")
    model.add(keras.Input(shape=(N_FEATURES,)))

    for i in range(n_layers):
        # Szerokość każdej warstwy z zestawu potęg 2 (typowe dla TinyML)
        units = trial.suggest_categorical(f"units_l{i}", [16, 32, 64, 128, 256])
        model.add(layers.Dense(units, activation='relu', kernel_regularizer=regularizers.l2(l2), name=f"dense_{i}"))
        if use_bn:
            model.add(layers.BatchNormalization(name=f"bn_{i}"))
        if dropout > 0:
            model.add(layers.Dropout(dropout, name=f"drop_{i}"))

    model.add(layers.Dense(N_CLASSES, activation='softmax', name="out"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def estimate_int8_kb(model):
    """
    Szacuje rozmiar modelu po kwantyzacji INT8.
    Reguła: ~1 bajt na parametr (wagi INT8) + narzut ~15% (bufory, metadane).
    To proxy - dokładny rozmiar mierzymy dopiero po realnej konwersji TFLite.
    """
    n_params = model.count_params()
    return n_params * 1.0 * 1.15 / 1024.0


def objective(trial):
    # Funkcja celu - zwraca (F1, rozmiar_KB) dla multi-objective
    keras.backend.clear_session()
    model = build_model(trial)

    batch = trial.suggest_categorical("batch_size", [128, 256, 512])

    # Krótki trening (strojenie musi być szybkie - pełny trening później)
    es = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=6, restore_best_weights=True, verbose=0)

    model.fit(X_tr, y_tr_oh, validation_data=(X_val, y_val_oh),
              epochs=40, batch_size=batch, callbacks=[es], verbose=0)

    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)
    size_kb = estimate_int8_kb(model)

    # Pruning nieobiecujących prób (tylko sensowne dla single-objective, w multi-objective raportujemy oba cele)
    trial.set_user_attr("n_params", int(model.count_params()))
    trial.set_user_attr("f1", float(f1))
    trial.set_user_attr("size_kb", float(size_kb))

    return f1, size_kb


def main(args):
    storage = f"sqlite:///{os.path.join(OUTPUT_DIR, 'optuna_mlp_study.db')}"

    study = optuna.create_study(
        study_name="mlp_multiobjective",
        storage=storage,
        directions=["maximize", "minimize"],   # F1 max, rozmiar min
        sampler=TPESampler(seed=RANDOM_SEED),
        load_if_exists=args.resume,
    )

    print(f"\nUruchamiam {args.trials} prób Optuna (multi-objective TPE)")
    print("Można przerwać (Ctrl+C) i wznowić z --resume.\n")

    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    # Front Pareto
    pareto = study.best_trials
    print(f"\nFRONT PARETO — {len(pareto)} niezdominowanych rozwiązań\n")
    print(f"{'trial':>6} {'F1':>8} {'rozmiar KB':>12} {'params':>8}")

    pareto_data = []
    for t in sorted(pareto, key=lambda x: x.values[1]):  # sortuj po rozmiarze
        f1, size = t.values
        params = t.user_attrs.get("n_params", 0)
        print(f"{t.number:>6} {f1:>8.4f} {size:>12.2f} {params:>8}")
        pareto_data.append({
            "trial": t.number,
            "f1": float(f1),
            "size_kb": float(size),
            "n_params": int(params),
            "params": t.params,
        })

    with open(os.path.join(OUTPUT_DIR, "optuna_mlp_pareto.json"), "w") as f:
        json.dump(pareto_data, f, indent=2)

    # Rekomendacja: najmniejszy model z F1 >= 0.98 (próg jakości)
    good = [d for d in pareto_data if d["f1"] >= 0.98]
    if good:
        rec = min(good, key=lambda d: d["size_kb"])
        print(f"\nREKOMENDACJA (najmniejszy przy F1>=0.98):")
        print(f"  trial {rec['trial']}: F1={rec['f1']:.4f}, " f"{rec['size_kb']:.2f} KB, {rec['n_params']} params")
        print(f"  hiperparametry: {json.dumps(rec['params'], indent=2)}")
        with open(os.path.join(OUTPUT_DIR, "optuna_mlp_best_params.json"), "w") as f:
            json.dump(rec, f, indent=2)
    else:
        print("\nBrak prób z F1>=0.98 - zwiększ liczbę prób lub epok.")

    # Wykresy
    try:
        import matplotlib.pyplot as plt

        # Pareto: wszystkie próby + front
        all_f1 = [t.values[0] for t in study.trials if t.values]
        all_size = [t.values[1] for t in study.trials if t.values]
        par_f1 = [d["f1"] for d in pareto_data]
        par_size = [d["size_kb"] for d in pareto_data]

        plt.figure(figsize=(8, 6))
        plt.scatter(all_size, all_f1, c='lightgray', s=30, label='wszystkie próby')
        order = np.argsort(par_size)
        plt.plot(np.array(par_size)[order], np.array(par_f1)[order], 'o-', c='crimson', markersize=8, label='front Pareto')
        plt.xlabel("Szacowany rozmiar INT8 [KB]")
        plt.ylabel("F1 (macro) na walidacji")
        plt.title("Optuna MLP - front Pareto (F1 vs rozmiar)")
        plt.legend(); plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "fig_optuna_mlp_pareto.png"), dpi=150)
        plt.close()
        print("\nfig_optuna_mlp_pareto.png")

        # Ważność hiperparametrów (dla celu F1)
        try:
            imp = optuna.importance.get_param_importances(
                study, target=lambda t: t.values[0])
            plt.figure(figsize=(8, 5))
            names = list(imp.keys())[::-1]
            vals  = list(imp.values())[::-1]
            plt.barh(names, vals, color='steelblue')
            plt.xlabel("Ważność dla F1")
            plt.title("Optuna MLP - ważność hiperparametrów")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "fig_optuna_mlp_importance.png"), dpi=150)
            plt.close()
            print("fig_optuna_mlp_importance.png")
        except Exception as e:
            print(f"  (pominięto wykres ważności: {e})")

    except ImportError:
        print("  (matplotlib niedostępny - pomijam wykresy)")

    print("\nSTROJENIE MLP ZAKOŃCZONE\n")
    print("Następny krok: przepisać najlepsze hiperparametry do 02_train_mlp.py i przetrenować pełny model, potem 05_quantization_pruning.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna tuning MLP (multi-objective)")
    parser.add_argument('--trials', type=int, default=60, help='Liczba prób (domyślnie 60; 30 gdy mało czasu)')
    parser.add_argument('--resume', action='store_true', help='Wznów istniejące studium z bazy SQLite')
    main(parser.parse_args())
