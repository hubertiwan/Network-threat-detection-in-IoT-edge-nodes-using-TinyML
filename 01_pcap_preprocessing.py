"""
Preprocessing PCAP - Sliding Windows (Edge-IIoTset dataset)

- wczytuje wszystkie pliki PCAP (ataki i ruch normalny)
- z każdego pakietu wyciąga 10 cech (size, proto, flags, IAT. porty, TTL)
- buduje sliding windows po 32 pakiety
- dla każdego okna oblica:
    a) 20 cech statystycznych - wejście dla MLP i CatBoost
    b) zachowuje surową sekwencję dla 1D CNN - 31x10
- dzieli na train/test (80/20)
- zapisuje do plików .npy

Wymagania:
    pip install scapy numpy scikit-learn
    
Użycie:
    python <nazwa> --data_dir "ścieżka do datasetu"
    
"""

import os
import sys
import glob
import json
import argparse
import warnings
import numpy as np
from collections import Counter

warnings.filterwarnings('ignore')

# Konfiguracja

WINDOW_SIZE = 32 # ilość pakietów w jedym oknie
STRIDE = 16 # krok przesuwania okna, nakłada się 50%
MAX_PACKETS_PER_FILE = 50000 # limit pakietów z jednego PCAP, brak dominacji jednego rodzjau
MAX_WINDOWS_PER_CLASS = 2000
OUTPUT_DIR = "outputs"
RANDOM_SEED = 42
TEST_SIZE = 0.2

# Mapowanie nazw plików na etykiety ataków
ATTACK_LABELS = {
    'backdoor':          'Backdoor',
    'ddos_http':         'DDoS_HTTP',
    'ddos http':         'DDoS_HTTP',
    'ddos_icmp':         'DDoS_ICMP',
    'ddos icmp':         'DDoS_ICMP',
    'ddos_tcp':          'DDoS_TCP',
    'ddos tcp':          'DDoS_TCP',
    'ddos_udp':          'DDoS_UDP',
    'ddos udp':          'DDoS_UDP',
    'mitm':              'MITM',
    'os_fingerprinting': 'Fingerprinting',
    'os fingerprinting': 'Fingerprinting',
    'password':          'Password',
    'port_scanning':     'Port_Scanning',
    'port scanning':     'Port_Scanning',
    'ransomware':        'Ransomware',
    'sql_injection':     'SQL_Injection',
    'sql injection':     'SQL_Injection',
    'uploading':         'Uploading',
    'vulnerability':     'Vuln_Scanner',
    'xss':               'XSS',
}

# Cechy wyciągnięte z każdego pakietu
PACKET_FEATURE_NAMES = [
    'packet_size',    # rozmiar pakietu w bajtach
    'protocol',    # 6=TCP, 17=UDP, 1=ICMP, 0=inne (ARP, LLC)
    'tcp_flags',  # flagi TCP jako int (SYN=2, ACK=16, RST=4, FIN=1)
    'iat',    # sekundy od poprzedniego pakietu
    'src_port',   # port źródłowy (0 jeśli nie TCP/UDP)
    'dst_port',   # port docelowy (0 jeśli nie TCP/UDP)
    'ttl',     # Time To Live (0 jeśli brak warstwy IP)
    'ip_len',   # długość pakietu IP (0 jeśli brak IP)
    'has_payload',  # 1 jeśli pakiet ma dane aplikacyjne, 0 jeśli nie
    'direction',   # 1=do urządzenia IoT, 0=od urządzenia (heurystyka)
]

# Cechy statystyczne obliczone z okna dla MLP i CatBoost - 20
STAT_FEATURE_NAMES = [
    'mean_pkt_size', 'std_pkt_size', 'min_pkt_size', 'max_pkt_size',
    'mean_iat', 'std_iat', 'min_iat', 'max_iat',
    'count_tcp', 'count_udp', 'count_other',
    'count_syn', 'count_ack', 'count_rst', 'count_fin',
    'n_unique_src_ports', 'n_unique_dst_ports',
    'mean_ttl',
    'total_bytes',
    'packets_per_second',
]

# Ekstrakcja cech z pakietu
'''
Parametry:
    packet - obiket scapy Packet
    prev_timestamlp - timestamp poprzedniego pakietu do obliczenia IAT
    iot_ips - zbiór adresów IP urządzen IoT dla direction
    
Zwraca:
    features - lista 10 lista float
    timestamp - timestamp tego pakietu
'''
def extract_packet_features(packet, prev_timestamp, iot_ips):
    from scapy.all import IP, TCP, UDP, ARP, ICMP
    
    timestamp = float(packet.time)
    size = len(packet)
    
    if packet.haslayer(TCP):
        proto = 6
    elif packet.haslayer(UDP):
        proto = 17
    elif packet.haslayer(ICMP):
        proto = 1
    elif packet.haslayer(ARP):
        proto = 2
    else:
        proto = 0
        
    # Flagi TCP (0 jeśli nie TCP)
    tcp_flags = 0
    if packet.haslayer(TCP):
        flags = packet[TCP].flags
        tcp_flags = int(flags)
        
    # IAT
    if prev_timestamp is None or prev_timestamp == 0:
        iat = 0.0
    else:
        iat = timestamp - prev_timestamp
        if iat < 0:
            iat = 0.0
        
    # Porty (0 jeśli nie TCP/UDP)
    src_port = 0
    dst_port = 0
    if packet.haslayer(TCP):
        src_port = packet[TCP].sport
        dst_port = packet[TCP].dport
    elif packet.haslayer(UDP):
        src_port = packet[UDP].sport
        dst_port = packet[UDP].dport
        
    # TTL i IP length
    ttl = 0
    ip_len = 0
    if packet.haslayer(IP):
        ttl = packet[IP].ttl
        ip_len = packet[IP].len if packet[IP].len else 0
    
    # Payload - czy pakiet posiada dane aplikacyjne
    has_payload = 0
    if packet.haslayer(TCP) and packet[TCP].payload:
        has_payload = 1 if len(packet[TCP].payload) > 0 else 0
    elif packet.haslayer(UDP) and packet[UDP].payload:
        has_payload = 1 if len(packet[UDP].payload) > 0 else 0
        
    # Direction: heurystyka — jeśli dst_ip jest w iot_ips → do IoT (1)
    direction = 0
    if packet.haslayer(IP):
        if packet[IP].dst in iot_ips:
            direction = 1
            
    features = [
        float(size),
        float(proto),
        float(tcp_flags),
        float(iat),
        float(src_port),
        float(dst_port),
        float(ttl),
        float(ip_len),
        float(has_payload),
        float(direction),
    ]
    
    return features, timestamp

def extract_all_packets(pcap_path, max_packets=None):
    # Zwraca packet_features (array (N, 10)) i timestamp (array (N,))
    from scapy.all import rdpcap
    
    print(f"Wczytywanie {os.path.basename(pcap_path)}", end="", flush=True)
    
    try:
        packets = rdpcap(pcap_path)
    except Exception as e:
        print(f"Błąd: {e}")
        return None, None
    
    total = len(packets)
    if max_packets is not None and max_packets > 0 and total > max_packets:
        # Losujemy początek ciągłego fragmentu pakietów.
        # Zachowujemy naturalną kolejność i ciągłość czasową ruchu.
        start_idx = np.random.randint(0, total - max_packets + 1)
        end_idx = start_idx + max_packets

        packets_subset = packets[start_idx:end_idx]

        print(f"{total} pakietów -> wybrano ciągły fragment \n{start_idx}:{end_idx} ({max_packets} pakietów)", end="", flush=True)
    else:
        packets_subset = packets
        print(f" {total} pakietów", end="", flush=True)
        
        
    # Wykrywa adresy IoT - najczęstrze adresy prywatne w pcap
    from scapy.all import IP
    ip_counter = Counter()
    for pkt in packets_subset[:1000]:
        if pkt.haslayer(IP):
            ip_counter[pkt[IP].src] += 1
            ip_counter[pkt[IP].dst] += 1
            
    # Filtruj adresy prywatne - 192.16, 172.16, 10.0
    private_ips = set()
    for ip, count in ip_counter.most_common(20):
        if ip.startswith('192.168.') or ip.startswith('10.') or ip.startswith('172.'):
            private_ips.add(ip)
            
    iot_ips = private_ips if private_ips else {"0.0.0.0"}
    
    # Ekstrakcja cech
    features_list = []
    timestamp_list = []
    prev_ts = None
    
    for pkt in packets_subset:
        feats, ts = extract_packet_features(pkt, prev_ts, iot_ips)
        features_list.append(feats)
        timestamp_list.append(ts)
        prev_ts = ts
        
    features_array = np.array(features_list, dtype=np.float32)
    timestamps_array = np.array(timestamp_list, dtype=np.float64)
    
    print(f" -> {len(features_list)} cech wyekstraktowanych")
    
    return features_array, timestamps_array

# Sliding windows
"""
Obliczanie 20 cech statystycznych z okna pakietów

Parametry: window (array (WINDOW_SIZE, 10)) - surowe cechy pakietów
Zwraca: stats (array (20,)) - cechy statystyczne
"""
def compute_window_stats(window):
    sizes = window[:, 0]         # packet_size
    protos = window[:, 1]        # protocol
    tcp_flags = window[:, 2]     # tcp_flags
    iats = window[:, 3]          # iat
    src_ports = window[:, 4]     # src_port
    dst_ports = window[:, 5]     # dst_port
    ttls = window[:, 6]          # ttl
        
    # Rozmiary pakietów
    mean_pkt_size = np.mean(sizes)
    std_pkt_size = np.std(sizes)
    min_pkt_size = np.min(sizes)
    max_pkt_size = np.max(sizes)

    # IAT pomijając pierwszy element, ktory równa się 0
    iats_valid = iats[1:] # pierwszy IAT jest zawsze 0
    if len(iats_valid) > 0 and np.any(iats_valid > 0):
        mean_iat = np.mean(iats_valid)
        std_iat = np.std(iats_valid)
        min_iat = np.min(iats_valid[iats_valid > 0]) if np.any(iats_valid > 0) else 0.0
        max_iat = np.max(iats_valid)
    else:
        mean_iat = std_iat = min_iat = max_iat = 0.0
        
    # Liczba pakietów per protokół
    count_tcp = np.sum(protos == 6)
    count_udp = np.sum(protos == 17)
    count_other = np.sum((protos != 6) & (protos != 17))
    
    # Flagi TCP (binarne maski: SYN=2, ACK=16, RST=4, FIN=1)
    count_syn = np.sum(np.bitwise_and(tcp_flags.astype(int), 2) > 0)
    count_ack = np.sum(np.bitwise_and(tcp_flags.astype(int), 16) > 0)
    count_rst = np.sum(np.bitwise_and(tcp_flags.astype(int), 4) > 0)
    count_fin = np.sum(np.bitwise_and(tcp_flags.astype(int), 1) > 0)
    
    # Unikalne porty
    n_unique_src = len(set(src_ports[src_ports > 0]))
    n_unique_dst = len(set(dst_ports[dst_ports > 0]))
    
    # Średni TTL
    ttls_nonzero = ttls[ttls > 0]
    mean_ttl = np.mean(ttls_nonzero) if len(ttls_nonzero) > 0 else 0.0
    
    # Łączna liczba bajtów w oknie
    total_bytes = np.sum(sizes)
    
    # Pakiety na sekundę (duration okna)
    duration = np.sum(iats_valid) if np.sum(iats_valid) > 0 else 1.0
    packets_per_second = len(window) / duration
    
    stats = np.array([
        mean_pkt_size, std_pkt_size, min_pkt_size, max_pkt_size,
        mean_iat, std_iat, min_iat, max_iat,
        count_tcp, count_udp, count_other,
        count_syn, count_ack, count_rst, count_fin,
        n_unique_src, n_unique_dst,
        mean_ttl,
        total_bytes,
        packets_per_second,
    ], dtype=np.float32)
    
    return stats

# Buduje sliding windows z sekwencji pakietów
"""
Parametry:
    - packet_features - array(N, 10)
    - window_size
    - stride - krok przesuwania
    
Zwraca:
    - windows_seq - array(n_windows, widnows_size, 10) surowe sekwencje dla CNN
    - windows_stats - array(n_windows, 20) cechy statystyczne dla MLP/CatBoost
"""
def build_sliding_windows(packet_features, window_size, stride):
    n_packets = len(packet_features)
    
    if n_packets < window_size:
        return np.array([]), np.array([])
    
    n_windows = (n_packets - window_size) // stride + 1
    
    windows_seq  = np.zeros((n_windows, window_size, 10), dtype=np.float32)
    windows_stats = np.zeros((n_windows, 20), dtype=np.float32)
    
    for i in range(n_windows):
        start = i * stride
        end = start + window_size
        window = packet_features[start:end]
        
        windows_seq[i] = window
        windows_stats[i] = compute_window_stats(window)
        
    return windows_seq, windows_stats

# Wykrywanie etykiety z nazwy pliku
"""
Wykrywa etykietę ataku na podstwie nazwy pliku pcap
"""
def detect_label(filepath):
    filename = os.path.basename(filepath).lower()
    parent = os.path.basename(os.path.dirname(filepath)).lower()
    
    # Jeśli plik jest w katalogu Normal traffic -> Normal
    if 'normal' in parent or 'normal' in os.path.dirname(filepath).lower():
        return 'Normal'
    
    # Szukanie dopasowania w ATTACK_LABELS
    for key, label in ATTACK_LABELS.items():
        if key in filename:
            return label
    
    print(f"Nie rozpoznano etykiety dla: {filename}")
    return 'Unknown'

# Skanowanie katalogu datasetu - zwraca ścieżka i etykieta
def find_all_pcaps(data_dir):
    pcap_files = []
    
    # Attack traffic
    attack_dir = os.path.join(data_dir, "Attack traffic")
    if os.path.exists(attack_dir):
        for f in glob.glob(os.path.join(attack_dir, "*.pcap")):
            label = detect_label(f)
            if label != 'Unknown':
                pcap_files.append((f, label))
    
    # Normal traffic (podkatalogi)
    normal_dir = os.path.join(data_dir, "Normal traffic")
    if os.path.exists(normal_dir):
        for subdir in os.listdir(normal_dir):
            subpath = os.path.join(normal_dir, subdir)
            if os.path.isdir(subpath):
                for f in glob.glob(os.path.join(subpath, "*.pcap")):
                    pcap_files.append((f, 'Normal'))
    
    return pcap_files

# Główna funckja
def main(args):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)
    
    print("Preprocessing pcap -> Sliding windows")
    print("Dataset: Edge-IIoTset")
    print(f"Windows size: {WINDOW_SIZE}, Stride: {STRIDE}")
    print(f"Max packets per file: {MAX_PACKETS_PER_FILE}")
    print("-"*20)
    
    # Skanowanie plików
    pcap_files = find_all_pcaps(args.data_dir)
    
    if not pcap_files:
        print(f"\nNie znaleziono plików PCAP w {args.data_dir}\nSprawdź ścieżkę")
        sys.exit(1)
        
    print(f"\nZnaleziono {len(pcap_files)} plików PCAP:")
    label_counts = Counter(label for _, label in pcap_files)
    for label, count in sorted(label_counts.items()):
        print(f" - {label:20s}: {count} plików")
        
    # Przetwarzanie każdego pliku PCAP
    all_seq = []    # lista tablic (n_windows, 32, 10)
    all_stats = []  # lista tablic (n_windows, 20)
    all_labels = [] # lista tablic (n_windows,) stringów
    
    # Ekstrakcja cech
    print("\nEkstrakcja cech z pcap\n")
    
    for pcap_path, label in pcap_files:
        print(f"\n [{label:15s}] {os.path.basename(pcap_path)}")
        
        # Wyciąganie cech z pakietów
        packet_features, timestamps = extract_all_packets(pcap_path, max_packets=MAX_PACKETS_PER_FILE)
        
        if packet_features is None or len(packet_features) < WINDOW_SIZE:
            print(f" Za mało pakietów ({len(packet_features) if packet_features is not None else 0}), pomijam")
            continue
            
        # Budowanie sliding windows
        windows_seq, windows_stats = build_sliding_windows(packet_features, WINDOW_SIZE, STRIDE)
        
        if len(windows_seq) == 0:
            print("Nie udało się zbudować okna")
            continue
        
        # Etykiety dla każdego okna
        window_labels = np.array([label] * len(windows_seq))
        
        all_seq.append(windows_seq)
        all_stats.append(windows_stats)
        all_labels.append(window_labels)
        
        print (f"   ->{len(windows_seq)} okien zbudowanych")

    # Łączenie wszystkich danych
    print("\nŁącznie danych\n")
    
    X_seq = np.concatenate(all_seq, axis=0)
    X_stats = np.concatenate(all_stats, axis=0)
    y_labels = np.concatenate(all_labels, axis=0)
    
    print(f"Łącznie PRZED balansowaniem: {len(X_seq)} okien")
    print(f"X_seq kształt:   {X_seq.shape}   (dla CNN)")
    print(f"X_stats kształt: {X_stats.shape}  (dla MLP/CatBoost)")
    
    # Rozkład klas przed balansowaniem
    print(f"\nRozkład klas PRZED balansowaniem:")
    label_dist = Counter(y_labels)
    for label, count in sorted(label_dist.items(), key=lambda x: -x[1]):
        pct = count / len(y_labels) * 100
        print(f"  {label:20s}: {count:6d} okien ({pct:5.1f}%)")
    
    # Balansowanie: ograniczenie liczby okien per klasa
    # Klasy z małą liczbą okien (np. MITM: 52) zostają w całości.
    # Klasy z dużą liczbą (np. DDoS: 3124) są losowo próbkowane do MAX.
    # Zapobiega to sytuacji gdy model uczy się głównie DDoS i ignoruje rzadkie ataki.
    
    if MAX_WINDOWS_PER_CLASS > 0:
        print(f"\n  Balansowanie: max {MAX_WINDOWS_PER_CLASS} okien per klasa...")
        
        balanced_indices = []
        for label in np.unique(y_labels):
            class_indices = np.where(y_labels == label)[0]
            
            if len(class_indices) > MAX_WINDOWS_PER_CLASS:
                # Losowe próbkowanie bez powtórzeń
                sampled = np.random.choice(
                    class_indices, MAX_WINDOWS_PER_CLASS, replace=False
                )
                balanced_indices.extend(sampled)
                print(f"    {label:20s}: {len(class_indices):5d} → {MAX_WINDOWS_PER_CLASS} (próbkowane)")
            else:
                balanced_indices.extend(class_indices)
                print(f"    {label:20s}: {len(class_indices):5d} → {len(class_indices)} (wszystkie)")
        
        balanced_indices = np.array(balanced_indices)
        np.random.shuffle(balanced_indices)
        
        X_seq = X_seq[balanced_indices]
        X_stats = X_stats[balanced_indices]
        y_labels = y_labels[balanced_indices]
    
    print(f"\nŁącznie PO balansowaniu: {len(X_seq)} okien")
    
    # Rozkład klas po balansowaniu
    print(f"\nRozkład klas po balansowaniu:")
    label_dist = Counter(y_labels)
    for label, count in sorted(label_dist.items(), key=lambda x: -x[1]):
        pct = count / len(y_labels) * 100
        print(f"  {label:20s}: {count:6d} okien ({pct:5.1f}%)")
    
    # Kodowanie etykiet
    from sklearn.preprocessing import LabelEncoder
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_labels)
    class_names = list(le.classes_)
    n_classes = len(class_names)
    
    print(f"\nKlasy ({n_classes}): {class_names}")
    
    # Normalizacja
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    
    # Podział train/test przed normalizacją
    (X_stats_train, X_stats_test,
     X_seq_train, X_seq_test,
     y_train, y_test) = train_test_split(
        X_stats, X_seq, y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_encoded
    )
    
    print(f"\nPodział train/test:")
    print(f"  Train: {len(y_train)} okien")
    print(f"  Test:  {len(y_test)} okien")
    
    # Normalizacja cech statystycznych (MLP/CatBoost)
    scaler_stats = StandardScaler()
    X_stats_train_scaled = scaler_stats.fit_transform(X_stats_train)
    X_stats_test_scaled = scaler_stats.transform(X_stats_test)
    
    # Normalizacja cech sekwencyjnych (CNN)
    # Normalizujemy per-cechę po wszystkich pakietach i wszystkich oknach
    n_train, win_size, n_feats = X_seq_train.shape
    
    # Reshape do 2D -> normalizacja -> reshape z powrotem
    X_seq_train_2d = X_seq_train.reshape(-1, n_feats)
    X_seq_test_2d = X_seq_test.reshape(-1, n_feats)
    
    scaler_seq = StandardScaler()
    X_seq_train_2d_scaled = scaler_seq.fit_transform(X_seq_train_2d)
    X_seq_test_2d_scaled = scaler_seq.transform(X_seq_test_2d)
    
    X_seq_train_scaled = X_seq_train_2d_scaled.reshape(n_train, win_size, n_feats).astype(np.float32)
    X_seq_test_scaled = X_seq_test_2d_scaled.reshape(len(y_test), win_size, n_feats).astype(np.float32)
    
    # Zapis
    print("\nZapis danych\n")
    
    # Cechy statystyczne (MLP/CatBoost)
    np.save(os.path.join(OUTPUT_DIR, "X_train_stats.npy"), X_stats_train_scaled.astype(np.float32))
    np.save(os.path.join(OUTPUT_DIR, "X_test_stats.npy"), X_stats_test_scaled.astype(np.float32))

    # Cechy statystyczne PRZED StandardScaler — potrzebne do live demo (replay_sender.py),
    # bo normalizację robi ESP32 (ma wbudowane stats_mean/stats_scale).
    np.save(os.path.join(OUTPUT_DIR, "X_test_stats_RAW.npy"), X_stats_test.astype(np.float32))

    # Sekwencje surowe (CNN)
    np.save(os.path.join(OUTPUT_DIR, "X_train_seq.npy"), X_seq_train_scaled)
    np.save(os.path.join(OUTPUT_DIR, "X_test_seq.npy"), X_seq_test_scaled)
    
    # Etykiety
    np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)
    
    # Metadane
    metadata = {
        'n_stat_features': int(X_stats_train_scaled.shape[1]),
        'n_seq_features': int(n_feats),
        'window_size': WINDOW_SIZE,
        'stride': STRIDE,
        'n_classes': n_classes,
        'class_names': class_names,
        'train_size': int(len(y_train)),
        'test_size': int(len(y_test)),
        'stat_feature_names': STAT_FEATURE_NAMES,
        'packet_feature_names': PACKET_FEATURE_NAMES,
        'max_packets_per_file': MAX_PACKETS_PER_FILE,
        'dataset': 'Edge-IIoTset',
    }
    with open(os.path.join(OUTPUT_DIR, "metadata_packet.json"), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Parametry scalera (do eksportu na ESP32)
    scaler_params = {
        'stats_mean': scaler_stats.mean_.tolist(),
        'stats_scale': scaler_stats.scale_.tolist(),
        'seq_mean': scaler_seq.mean_.tolist(),
        'seq_scale': scaler_seq.scale_.tolist(),
        'stat_feature_names': STAT_FEATURE_NAMES,
        'packet_feature_names': PACKET_FEATURE_NAMES,
    }
    with open(os.path.join(OUTPUT_DIR, "scaler_params.json"), 'w') as f:
        json.dump(scaler_params, f, indent=2)
    
    # Rozmiary plików
    print("\nZapisane pliki:")
    for fname in ["X_train_stats.npy", "X_test_stats.npy",
                   "X_train_seq.npy", "X_test_seq.npy",
                   "y_train.npy", "y_test.npy",
                   "metadata_packet.json", "scaler_params.json"]:
        fpath = os.path.join(OUTPUT_DIR, fname)
        size = os.path.getsize(fpath) / 1024
        print(f"  {fname:30s}: {size:>8.1f} KB")
    
    # Podsumowanie
    print("Preprocessing zakończony")
    print(f"  Okna treningowe: {len(y_train)}")
    print(f"  Okna testowe:    {len(y_test)}")
    print(f"  Klasy:           {n_classes}")
    print(f"  Cechy stat (MLP/CatBoost): {X_stats_train_scaled.shape[1]}")
    print(f"  Cechy seq (CNN):           ({WINDOW_SIZE}, {n_feats})")
    #print(f"\nNastępny krok:")
    #print(f"  python 02_train_mlp.py")
    #print(f"  python 03_train_1dcnn.py")
    #print(f"  python 04_train_catboost.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocessing PCAP -> sliding windows dla TinyML IDS"
    )
    parser.add_argument(
        '--data_dir', type=str, required=True,
        help='Ścieżka do katalogu "Edge-IIoTset dataset" z podkatalogami Attack/Normal'
    )
    parser.add_argument(
        '--window_size', type=int, default=WINDOW_SIZE,
        help=f'Rozmiar okna pakietów (domyślnie: {WINDOW_SIZE})'
    )
    parser.add_argument(
        '--stride', type=int, default=STRIDE,
        help=f'Krok przesuwania okna (domyślnie: {STRIDE})'
    )
    parser.add_argument(
        '--max_packets', type=int, default=MAX_PACKETS_PER_FILE,
        help=f'Max pakietów z jednego PCAP (domyślnie: {MAX_PACKETS_PER_FILE})'
    )
    parser.add_argument(
        '--max_windows_per_class', type=int, default=MAX_WINDOWS_PER_CLASS,
        help=f'Max okien per klasa — balansowanie (domyślnie: {MAX_WINDOWS_PER_CLASS}, 0=wyłączone)'
    )
    
    args = parser.parse_args()
    
    # Nadpisz globalne jeśli podane z cli
    WINDOW_SIZE = args.window_size
    STRIDE = args.stride
    MAX_PACKETS_PER_FILE = args.max_packets
    MAX_WINDOWS_PER_CLASS = args.max_windows_per_class
    
    main(args)
