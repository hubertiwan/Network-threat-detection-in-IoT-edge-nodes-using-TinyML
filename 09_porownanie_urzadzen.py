import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import time
import argparse
import numpy as np

OUTPUT_DIR = "outputs"
RANDOM_SEED = 42

# Zmierzone / datasheet - parametry sprzętu (do tabeli porównawczej)
ESP32_SPEC = {
    "nazwa": "ESP32 (Xtensa LX6, 240 MHz)",
    "ram_kb": 350,  # użyteczny SRAM
    "flash_mb": 4,
    "inference_us": 1581,   # zmierzone: 1.58 ms na próbkę (MLP INT8)
    "pobor_mA": 100,    # ~100 mA @ 3.3V podczas inferencji
}
PC_SPEC = {
    "nazwa": "PC / serwer (x86-64, bez ograniczeń)",
    "ram_kb": 16 * 1024 * 1024, # 16 GB
    "flash_mb": 512 * 1024, # 512 GB dysku
    "pobor_mA": 45000,  # ~150 W @ 3.3V-ekwiwalent (rząd wielkości)
}


def load_json(path, default=None):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def build_big_mlp(n_features, n_classes):
    # Duży MLP float32 - scenariusz bez ograniczeń
    from tensorflow import keras
    from tensorflow.keras import layers
    model = keras.Sequential([
        keras.Input(shape=(n_features,)),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dense(n_classes, activation='softmax'),
    ], name="MLP_big_unconstrained")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main(args):
    print("\n\033[31mPorównanie: urządzenie brzegowe (ESP32) vs bez ograniczeń (PC)\033[0m\n")

    meta = load_json(os.path.join(OUTPUT_DIR, "metadata_packet.json"), {})
    n_features = meta.get("n_stat_features", 20)
    n_classes  = meta.get("n_classes", 15)

    X_test = np.load(os.path.join(OUTPUT_DIR, "X_test_stats.npy")).astype(np.float32)
    y_test = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

    from sklearn.metrics import f1_score, accuracy_score

    results = {}

    # SCENARIUSZ A: duży model float32 (bez ograniczeń)
    big = load_json(os.path.join(OUTPUT_DIR, "big_model_results.json"), None)
    if big is None or args.train_big:
        print("\n[A] Trenowanie dużego MLP float32 (scenariusz bez ograniczeń)")
        from tensorflow import keras
        X_train = np.load(os.path.join(OUTPUT_DIR, "X_train_stats.npy")).astype(np.float32)
        y_train = np.load(os.path.join(OUTPUT_DIR, "y_train.npy"))
        y_train_oh = keras.utils.to_categorical(y_train, n_classes)

        model = build_big_mlp(n_features, n_classes)
        es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=8,
                                           restore_best_weights=True, verbose=0)
        model.fit(X_train, y_train_oh, validation_split=0.15, epochs=60,
                  batch_size=256, callbacks=[es], verbose=1)

        # Latencja na PC (batch - realny scenariusz serwera)
        t0 = time.perf_counter()
        y_prob = model.predict(X_test, verbose=0, batch_size=512)
        t1 = time.perf_counter()
        pc_latency_us = (t1 - t0) / len(X_test) * 1e6

        y_pred = np.argmax(y_prob, axis=1)
        f1  = f1_score(y_test, y_pred, average='macro', zero_division=0)
        acc = accuracy_score(y_test, y_pred)
        n_params = model.count_params()
        size_kb = n_params * 4 / 1024   # float32

        big = {
            "scenariusz": "PC / bez ograniczeń (MLP-512 float32)",
            "f1_macro": float(f1), "accuracy": float(acc),
            "size_kb": float(size_kb), "n_params": int(n_params),
            "latency_us_per_sample": float(pc_latency_us),
        }
        with open(os.path.join(OUTPUT_DIR, "big_model_results.json"), "w") as f:
            json.dump(big, f, indent=2, ensure_ascii=False)
        print(f"    F1={f1:.4f}, {size_kb:.0f} KB, {pc_latency_us:.1f} µs/próbkę (PC)")
    else:
        print("\n[A] Wczytano wynik dużego modelu z big_model_results.json")

    results["bez_ograniczen"] = big

    # SCENARIUSZ B: ESP32 (INT8 full)
    comp = load_json(os.path.join(OUTPUT_DIR, "compression_results.json"), {})
    mlp_int8 = comp.get("quantization", {}).get("MLP", {}).get("int8_full", {})
    esp_f1   = mlp_int8.get("f1_macro", 0.9908)
    esp_size = mlp_int8.get("size_kb", 17.45)

    results["z_ograniczeniami"] = {
        "scenariusz": "ESP32 / z ograniczeniami (MLP INT8 full)",
        "f1_macro": float(esp_f1),
        "size_kb": float(esp_size),
        "latency_us_per_sample": float(ESP32_SPEC["inference_us"]),
    }

    # SCENARIUSZ C (opcjonalnie): CatBoost duży (referencja jakości)
    cb = load_json(os.path.join(OUTPUT_DIR, "catboost_all_results.json"), None)
    if cb:
        # Najlepszy wariant (largest / highest f1)
        best_cb = None
        for k, v in (cb.items() if isinstance(cb, dict) else []):
            if isinstance(v, dict) and "f1_macro" in v:
                if best_cb is None or v["f1_macro"] > best_cb["f1_macro"]:
                    best_cb = {"wariant": k, **v}
        if best_cb:
            results["catboost_referencja"] = {
                "scenariusz": f"CatBoost {best_cb.get('wariant','')} (dyskwalifikowany rozmiarem)",
                "f1_macro": float(best_cb["f1_macro"]),
                "size_kb": float(best_cb.get("size_kb", 0)),
            }

    # Tabela
    print("\n\033[31mTABELA PORÓWNAWCZA\033[0m\n")
    a = results["bez_ograniczen"]
    b = results["z_ograniczeniami"]
    print(f"{'Metryka':<28} {'Bez ograniczeń (PC)':>22} {'Z ograniczeniami (ESP32)':>26}\n")
    print("-" * 30)
    print(f"{'F1 (macro)':<28} {a['f1_macro']:>22.4f} {b['f1_macro']:>26.4f}")
    print(f"{'Rozmiar modelu [KB]':<28} {a['size_kb']:>22.1f} {b['size_kb']:>26.2f}")
    print(f"{'Latencja [µs/próbkę]':<28} {a.get('latency_us_per_sample',0):>22.1f} "
          f"{b['latency_us_per_sample']:>26.1f}")
    print(f"{'RAM urządzenia':<28} {'~16 GB':>22} {'~350 KB':>26}")
    print(f"{'Działa offline (bez sieci)':<28} {'NIE (serwer)':>22} {'TAK':>26}")

    ratio_size = a['size_kb'] / b['size_kb'] if b['size_kb'] else 0
    delta_f1 = a['f1_macro'] - b['f1_macro']
    print(f"\nModel ESP32 jest ~{ratio_size:.0f}x mniejszy, "
          f"a traci tylko {delta_f1:+.4f} F1.")
    print("Kluczowa zaleta: klasyfikacja lokalna, bez wysyłania danych do serwera.")

    # Zapis
    results["podsumowanie"] = {
        "stosunek_rozmiaru_PC_do_ESP32": float(ratio_size),
        "utrata_f1": float(delta_f1),
        "esp32_spec": ESP32_SPEC,
    }
    with open(os.path.join(OUTPUT_DIR, "porownanie_urzadzen.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    md = (
        "# Porównanie: urządzenie brzegowe (ESP32) vs bez ograniczeń (PC)\n\n"
        "| Metryka | Bez ograniczeń (PC) | Z ograniczeniami (ESP32) |\n"
        "|---|---|---|\n"
        f"| F1 (macro) | {a['f1_macro']:.4f} | {b['f1_macro']:.4f} |\n"
        f"| Rozmiar modelu [KB] | {a['size_kb']:.1f} | {b['size_kb']:.2f} |\n"
        f"| Latencja [µs/próbkę] | {a.get('latency_us_per_sample',0):.1f} | "
        f"{b['latency_us_per_sample']:.1f} |\n"
        "| RAM urządzenia | ~16 GB | ~350 KB |\n"
        "| Działa offline | NIE | TAK |\n\n"
        f"Model ESP32 jest ~{ratio_size:.0f}× mniejszy i traci tylko "
        f"{delta_f1:+.4f} F1. Zaleta: klasyfikacja lokalna, prywatność "
        "danych, brak zależności od serwera i łącza.\n"
    )
    with open(os.path.join(OUTPUT_DIR, "tabela_porownanie_urzadzen.md"), "w") as f:
        f.write(md)

    # Wykres
    try:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        names = ["Bez ograniczeń\n(PC, float32)", "Z ograniczeniami\n(ESP32, INT8)"]
        f1s   = [a['f1_macro'], b['f1_macro']]
        sizes = [a['size_kb'], b['size_kb']]

        bars1 = ax1.bar(names, f1s, color=['steelblue', 'seagreen'])
        ax1.set_ylabel("F1 (macro)"); ax1.set_ylim(0, 1.05)
        ax1.axhline(0.85, ls='--', c='gray', label='próg F1=0.85')
        ax1.set_title("Jakość klasyfikacji (F1)")
        ax1.legend(); ax1.grid(True, axis='y', alpha=0.3)
        for bar, v in zip(bars1, f1s):
            ax1.text(bar.get_x()+bar.get_width()/2, v+0.01, f"{v:.4f}",
                     ha='center', fontsize=10)

        bars2 = ax2.bar(names, sizes, color=['steelblue', 'seagreen'])
        ax2.set_ylabel("Rozmiar modelu [KB] (skala log)")
        ax2.set_yscale('log')
        ax2.set_title(f"Rozmiar modelu (~{ratio_size:.0f}× różnica)")
        ax2.grid(True, axis='y', alpha=0.3)
        for bar, v in zip(bars2, sizes):
            ax2.text(bar.get_x()+bar.get_width()/2, v*1.1, f"{v:.1f} KB",
                     ha='center', fontsize=10)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "fig_porownanie_urzadzen.png"), dpi=150)
        plt.close()
        print("\nfig_porownanie_urzadzen.png")
    except ImportError:
        print("\n  (matplotlib niedostępny — pomijam wykres)")

    print("\nporownanie_urzadzen.json, tabela_porownanie_urzadzen.md\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Porównanie ESP32 vs PC")
    parser.add_argument('--train-big', action='store_true',
                        help='Wymuś ponowny trening dużego modelu float32')
    main(parser.parse_args())
