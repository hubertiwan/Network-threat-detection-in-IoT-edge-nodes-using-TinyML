"""
SHUFFLE TEST: MLP vs 1D CNN

Czy 1D CNN ma przewagę nad MLP gdy dane mają strukturę czasową?

Metodologia:
    1. Wczytywanie wytrenowanych modeli MLP i CNN
    2. Ewaluacja obydwu na oryginalnych danych testowych -> F1_original
    3. Pomieszanie kolejności pakietów w każdym oknie testowym (losowo)
    4. Ewaluacja obydwu na pomieszanych danych -> F1_shuffled

Hipoteza:
    - MLP: F1_original podobne do F1_shuffled (MLP dostaje cechy statystyczne — są identyczne niezależnie od kolejności pakietów)
    - CNN: F1_original > F1_shuffled (Conv1D szuka wzorców w kolejności pakietów — po pomieszaniu te wzorce znikają)

Jeśli delta_CNN > delta_MLP -> CNN faktycznie wykorzystuje strukturę czasową.
Empiryczne potwierdzenie dlaczego CNN jest właściwą architekturą dla danych sekwencyjnych (pakiet-level), a MLP dla agregatów (flow-level).

Użycie: python 04b_shuffle_test.py

Wymaga: wytrenowane modele mlp_model.keras i cnn1d_model.keras (skrypty 02 i 03)
"""
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import tensorflow as tf
from tensorflow import keras

OUTPUT_DIR = "outputs"
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def compute_stats_from_window(window):
    """
    Oblicza 20 cech statystycznych z okna pakietów.
    Identyczna logika co w 01_pcap_preprocessing.py -> compute_window_stats.
    
    Potrzebna żeby przeliczyć cechy statystyczne po pomieszaniu kolejności.
    MLP dostaje cechy statystyczne, więc po shufflu trzeba je przeliczyć.
    """
    sizes = window[:, 0]
    protos = window[:, 1]
    tcp_flags = window[:, 2]
    iats = window[:, 3]
    src_ports = window[:, 4]
    dst_ports = window[:, 5]
    ttls = window[:, 6]

    mean_pkt_size = np.mean(sizes)
    std_pkt_size = np.std(sizes)
    min_pkt_size = np.min(sizes)
    max_pkt_size = np.max(sizes)

    iats_valid = iats[1:]
    if len(iats_valid) > 0 and np.any(iats_valid > 0):
        mean_iat = np.mean(iats_valid)
        std_iat = np.std(iats_valid)
        min_iat = np.min(iats_valid[iats_valid > 0]) if np.any(iats_valid > 0) else 0.0
        max_iat = np.max(iats_valid)
    else:
        mean_iat = std_iat = min_iat = max_iat = 0.0

    count_tcp = np.sum(protos == 6)
    count_udp = np.sum(protos == 17)
    count_other = np.sum((protos != 6) & (protos != 17))

    count_syn = np.sum(np.bitwise_and(tcp_flags.astype(int), 2) > 0)
    count_ack = np.sum(np.bitwise_and(tcp_flags.astype(int), 16) > 0)
    count_rst = np.sum(np.bitwise_and(tcp_flags.astype(int), 4) > 0)
    count_fin = np.sum(np.bitwise_and(tcp_flags.astype(int), 1) > 0)

    n_unique_src = len(set(src_ports[src_ports > 0]))
    n_unique_dst = len(set(dst_ports[dst_ports > 0]))

    ttls_nz = ttls[ttls > 0]
    mean_ttl = np.mean(ttls_nz) if len(ttls_nz) > 0 else 0.0

    total_bytes = np.sum(sizes)

    duration = np.sum(iats_valid) if np.sum(iats_valid) > 0 else 1.0
    pps = len(window) / duration

    return np.array([
        mean_pkt_size, std_pkt_size, min_pkt_size, max_pkt_size,
        mean_iat, std_iat, min_iat, max_iat,
        count_tcp, count_udp, count_other,
        count_syn, count_ack, count_rst, count_fin,
        n_unique_src, n_unique_dst,
        mean_ttl, total_bytes, pps,
    ], dtype=np.float32)


def main():
    print("\n\033[31mShuffle test - czy CNN wykorzystuje strukturę czasową?\033[0m\n")

    # Wczytanie modeli
    mlp_path = os.path.join(OUTPUT_DIR, "mlp_model.keras")
    cnn_path = os.path.join(OUTPUT_DIR, "cnn1d_model.keras")

    if not os.path.exists(mlp_path) or not os.path.exists(cnn_path):
        print("\nBrak modeli. Uruchom najpierw:")
        print("   python 02_train_mlp.py")
        print("   python 03_train_1dcnn.py")
        return

    mlp_model = keras.models.load_model(mlp_path)
    cnn_model = keras.models.load_model(cnn_path)
    print("Modele wczytane")

    # Wczytanie danych
    X_test_seq = np.load(os.path.join(OUTPUT_DIR, "X_test_seq.npy")).astype(np.float32)
    X_test_stats = np.load(os.path.join(OUTPUT_DIR, "X_test_stats.npy")).astype(np.float32)
    y_test = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

    with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
        meta = json.load(f)

    # Wczytaj parametry scalera (potrzebne do przeliczenia stats po shufflu)
    with open(os.path.join(OUTPUT_DIR, "scaler_params.json")) as f:
        scaler = json.load(f)

    stats_mean = np.array(scaler['stats_mean'], dtype=np.float32)
    stats_scale = np.array(scaler['stats_scale'], dtype=np.float32)
    seq_mean = np.array(scaler['seq_mean'], dtype=np.float32)
    seq_scale = np.array(scaler['seq_scale'], dtype=np.float32)

    print(f"Test: {len(y_test)} okien, {meta['n_classes']} klas")

    # Test na oryginalnych danych
    print("\033[31mTEST A: Oryginalna kolejność pakietów\033[0m")

    mlp_pred_orig = np.argmax(mlp_model.predict(X_test_stats, verbose=0), axis=1)
    cnn_pred_orig = np.argmax(cnn_model.predict(X_test_seq, verbose=0), axis=1)

    mlp_f1_orig = f1_score(y_test, mlp_pred_orig, average='macro', zero_division=0)
    cnn_f1_orig = f1_score(y_test, cnn_pred_orig, average='macro', zero_division=0)
    mlp_acc_orig = accuracy_score(y_test, mlp_pred_orig)
    cnn_acc_orig = accuracy_score(y_test, cnn_pred_orig)

    print(f"  MLP: Accuracy={mlp_acc_orig*100:.2f}%, F1={mlp_f1_orig:.4f}")
    print(f"  CNN: Accuracy={cnn_acc_orig*100:.2f}%, F1={cnn_f1_orig:.4f}")

    # Shuffle sekwencji
    print("\nShuffling: Losowe pomieszanie kolejności pakietów w oknach\n")

    # Odwróć normalizację sekwencji żeby mieć surowe wartości
    X_test_seq_raw = X_test_seq * seq_scale + seq_mean

    # Pomieszanie kolejności pakietów w każdym oknie niezależnie
    X_test_seq_shuffled_raw = X_test_seq_raw.copy()
    for i in range(len(X_test_seq_shuffled_raw)):
        perm = np.random.permutation(X_test_seq_shuffled_raw.shape[1])
        X_test_seq_shuffled_raw[i] = X_test_seq_shuffled_raw[i, perm, :]

    # Normalizacja pomieszanych sekwencji z powrotem (dla CNN)
    n_test = len(X_test_seq_shuffled_raw)
    X_shuffled_2d = X_test_seq_shuffled_raw.reshape(-1, meta['n_seq_features'])
    X_shuffled_2d_norm = (X_shuffled_2d - seq_mean) / np.where(seq_scale == 0, 1.0, seq_scale)
    X_test_seq_shuffled = X_shuffled_2d_norm.reshape(n_test, meta['window_size'],
                                                       meta['n_seq_features']).astype(np.float32)

    # Przeliczenie cech statystycznych z pomieszanych okien (dla MLP)
    # Cechy statystyczne (mean, count, std) są identyczne po przemieszaniu bo mean(shuffled) = mean(original), count(shuffled) = count(original)
    # Jedyna różnica: IAT (inter-arrival time) się zmieni bo kolejność pakietów inna
    # Ale w naszym compute_stats IAT jest liczony z kolumny iat w oknie, która po shufflu ma inne wartości w innych pozycjach
    
    # Wniosek: cechy statystyczne MLP są prawie identyczne po shufflu
    # Tylko min_iat i std_iat mogą się nieznacznie zmienić
    # To potwierdza, że MLP nie korzysta z kolejności

    X_test_stats_shuffled = np.zeros_like(X_test_stats)
    for i in range(n_test):
        raw_stats = compute_stats_from_window(X_test_seq_shuffled_raw[i])
        # Normalizacja tymi samymi parametrami co oryginalny scaler
        X_test_stats_shuffled[i] = (raw_stats - stats_mean) / np.where(stats_scale == 0, 1.0, stats_scale)

    print(f"        Pomieszano {n_test} okien")

    #  Test na pomieszanych danych
    print("\n\033[31mTEST B: Pomieszana kolejność pakietów\033[0m\n")

    mlp_pred_shuf = np.argmax(mlp_model.predict(X_test_stats_shuffled, verbose=0), axis=1)
    cnn_pred_shuf = np.argmax(cnn_model.predict(X_test_seq_shuffled, verbose=0), axis=1)

    mlp_f1_shuf = f1_score(y_test, mlp_pred_shuf, average='macro', zero_division=0)
    cnn_f1_shuf = f1_score(y_test, cnn_pred_shuf, average='macro', zero_division=0)
    mlp_acc_shuf = accuracy_score(y_test, mlp_pred_shuf)
    cnn_acc_shuf = accuracy_score(y_test, cnn_pred_shuf)

    print(f"  MLP: Accuracy={mlp_acc_shuf*100:.2f}%, F1={mlp_f1_shuf:.4f}")
    print(f"  CNN: Accuracy={cnn_acc_shuf*100:.2f}%, F1={cnn_f1_shuf:.4f}")

    # Porównanie
    print("\033[31mWyniki shuffle test\033[0m")

    delta_mlp_f1 = mlp_f1_orig - mlp_f1_shuf
    delta_cnn_f1 = cnn_f1_orig - cnn_f1_shuf
    delta_mlp_acc = mlp_acc_orig - mlp_acc_shuf
    delta_cnn_acc = cnn_acc_orig - cnn_acc_shuf

    print(f"\n{'Model':<8} {'F1 oryg.':>10} {'F1 shuf.':>10} {'Δ F1':>10} {'Acc oryg.':>10} {'Acc shuf.':>10} {'Δ Acc':>10}")
    print("-" * 30)
    print(f"{'MLP':<8} {mlp_f1_orig:>10.4f} {mlp_f1_shuf:>10.4f} {delta_mlp_f1:>+10.4f} "
          f"{mlp_acc_orig*100:>9.2f}% {mlp_acc_shuf*100:>9.2f}% {delta_mlp_acc*100:>+9.2f}%")
    print(f"{'CNN':<8} {cnn_f1_orig:>10.4f} {cnn_f1_shuf:>10.4f} {delta_cnn_f1:>+10.4f} "
          f"{cnn_acc_orig*100:>9.2f}% {cnn_acc_shuf*100:>9.2f}% {delta_cnn_acc*100:>+9.2f}%")

    print(f"\n{'-' * 30}")
    if delta_cnn_f1 > delta_mlp_f1 + 0.01:
        print("CNN wykorzystuje strukturę czasową")
        print(f"  CNN traci {delta_cnn_f1:.4f} F1 po pomieszaniu, MLP traci {delta_mlp_f1:.4f}")
        print(f"  Różnica: CNN jest o {(delta_cnn_f1 - delta_mlp_f1):.4f} bardziej wrażliwy na kolejność")
        print(f"  -> 1D CNN jest właściwą architekturą dla danych packet-level")
    elif abs(delta_cnn_f1 - delta_mlp_f1) <= 0.01:
        print("BRAK ISTOTNEJ RÓŻNICY")
        print(f"  Oba modele reagują podobnie na shuffle (Δ ≈ {delta_cnn_f1:.4f})")
        print(f"  -> Struktura czasowa nie wnosi dużo informacji dla tego datasetu")
        print(f"  -> MLP jest lepszym wyborem (prostszy, mniejszy)")
    else:
        print("!!! NIEOCZEKIWANY WYNIK: MLP bardziej wrażliwy niż CNN")
        print(f"  Wymagana dalsza analiza")

    # Zapis wyników
    results = {
        'mlp_f1_original': float(mlp_f1_orig),
        'mlp_f1_shuffled': float(mlp_f1_shuf),
        'mlp_delta_f1': float(delta_mlp_f1),
        'cnn_f1_original': float(cnn_f1_orig),
        'cnn_f1_shuffled': float(cnn_f1_shuf),
        'cnn_delta_f1': float(delta_cnn_f1),
        'cnn_uses_temporal': bool(delta_cnn_f1 > delta_mlp_f1 + 0.01),
    }
    with open(os.path.join(OUTPUT_DIR, "shuffle_test_results.json"), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nWyniki: {OUTPUT_DIR}/shuffle_test_results.json")

    # Wykres
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(2)
    width = 0.35

    bars1 = ax.bar(x - width/2, [mlp_f1_orig, cnn_f1_orig], width, label='Oryginalna kolejność', color=['steelblue', 'forestgreen'])
    bars2 = ax.bar(x + width/2, [mlp_f1_shuf, cnn_f1_shuf], width, label='Pomieszana kolejność', color=['lightsteelblue', 'lightgreen'], edgecolor='gray', linestyle='--')

    ax.set_ylabel('F1-Score (macro)')
    ax.set_title('Shuffle Test: wpływ kolejności pakietów na F1')
    ax.set_xticks(x)
    ax.set_xticklabels(['MLP\n(cechy statystyczne)', 'CNN\n(sekwencja pakietów)'])
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    # Adnotacje z deltą
    for i, (orig, shuf, delta) in enumerate([(mlp_f1_orig, mlp_f1_shuf, delta_mlp_f1), (cnn_f1_orig, cnn_f1_shuf, delta_cnn_f1)]):
        ax.annotate(f'delta = {delta:+.4f}', xy=(i, min(orig, shuf) - 0.03), ha='center', fontsize=10, fontweight='bold', color='red' if abs(delta) > 0.01 else 'gray')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_shuffle_test.png"), dpi=150)
    plt.close()
    print(f"Wykres: {OUTPUT_DIR}/fig_shuffle_test.png")


if __name__ == "__main__":
    main()
