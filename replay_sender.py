"""
replay_sender.py — odtwarzanie okien ataków Edge-IIoTset do ESP32 (live demo)

Para do firmware IDS_LIVE_hybrydowy.ino.

Wysyła prawdziwe okna testowe (20 cech statystycznych) z Edge-IIoTset do ESP32 przez TCP, symulując strumień ruchu w czasie rzeczywistym.
ESP32 klasyfikuje każde okno lokalnie i odsyła wynik.
Skrypt zlicza zgodność (czy predykcja ESP32 == prawdziwa etykieta okna) - to daje live accuracy.

Wysyłamy cechy surowe (przed StandardScaler), bo normalizację robi ESP32 (ma wbudowane stats_mean/stats_scale).
Dlatego potrzebny jest plik z surowymi cechami: X_test_stats_RAW.npy.
Jeśli tylko znormalizowane X_test_stats.npy, użyć flagi --denormalize (odwróci StandardScaler ze
scaler_params.json) albo wysłać już znormalizowane z flagą --already-normalized
(wtedy w firmware trzeba pominąć normalizację - uwaga na końcu).

Użycie:
    python replay_sender.py 192.168.1.42
    python replay_sender.py 192.168.1.42 --delay 0.3 --limit 100
    python replay_sender.py 192.168.1.42 --attacks-only

"""
import os
import sys
import json
import time
import socket
import argparse
import numpy as np

OUTPUT_DIR = "outputs"


def load_data(args):
    #Wczytuje okna testowe (surowe cechy) i etykiety
    y = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

    raw_path = os.path.join(OUTPUT_DIR, "X_test_stats_RAW.npy")
    norm_path = os.path.join(OUTPUT_DIR, "X_test_stats.npy")

    if os.path.exists(raw_path):
        X = np.load(raw_path).astype(np.float32)
        print(f"Wczytano surowe cechy: {raw_path}")
    elif args.denormalize and os.path.exists(norm_path):
        # Odwróć StandardScaler: raw = norm * scale + mean
        X_norm = np.load(norm_path).astype(np.float32)
        with open(os.path.join(OUTPUT_DIR, "scaler_params.json")) as f:
            sc = json.load(f)
        mean = np.array(sc["mean"], dtype=np.float32)
        scale = np.array(sc["scale"], dtype=np.float32)
        X = X_norm * scale + mean
        print("Odwrócono StandardScaler (denormalizacja) z X_test_stats.npy")
    else:
        print("BŁĄD: brak X_test_stats_RAW.npy.")
        print("  Wygenerować go w 01_pcap_preprocessing.py (zapisać cechy przed")
        print("  StandardScaler jako X_test_stats_RAW.npy), albo użyć")
        print("  --denormalize gdy masz scaler_params.json.")
        sys.exit(1)

    with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
        meta = json.load(f)
    class_names = meta["class_names"]
    return X, y, class_names


def main(args):
    X, y, class_names = load_data(args)

    # Filtry
    idx = np.arange(len(X))
    if args.attacks_only:
        normal_id = class_names.index("Normal") if "Normal" in class_names else -1
        idx = idx[y[idx] != normal_id]
    if args.shuffle:
        np.random.default_rng(42).shuffle(idx)
    if args.limit:
        idx = idx[:args.limit]

    print(f"Do wysłania: {len(idx)} okien"
          f"{' (tylko ataki)' if args.attacks_only else ''}")
    print(f"Łączenie z ESP32 {args.ip}:{args.port} ...")

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect((args.ip, args.port))
    print("Połączono. Start strumienia.\n")

    correct = 0
    total = 0
    alerts = 0
    per_class_correct = {}
    per_class_total = {}

    buf = ""
    t_start = time.time()
    for k, i in enumerate(idx):
        feat = X[i]
        true_lbl = class_names[y[i]]
        line = ",".join(f"{v:.6f}" for v in feat) + "\n"
        s.sendall(line.encode())

        # Odbierz odpowiedź (PRED,<klasa>,<pewnosc>,<us>)
        try:
            while "\n" not in buf:
                data = s.recv(256).decode(errors="ignore")
                if not data:
                    break
                buf += data
        except socket.timeout:
            print(f"  [timeout na oknie {k}] — pomijam")
            continue

        resp, _, buf = buf.partition("\n")
        parts = resp.strip().split(",")
        if len(parts) >= 4 and parts[0] == "PRED":
            pred_lbl = parts[1]
            conf = float(parts[2])
            us = int(parts[3])
            total += 1
            per_class_total[true_lbl] = per_class_total.get(true_lbl, 0) + 1
            ok = (pred_lbl == true_lbl)
            if ok:
                correct += 1
                per_class_correct[true_lbl] = per_class_correct.get(true_lbl, 0) + 1
            if pred_lbl != "Normal":
                alerts += 1

            flag = "OK " if ok else "MISS"
            alert = "<<ALERT" if pred_lbl != "Normal" else ""
            print(f"[{k+1:4d}] praw={true_lbl:<13} "
                  f"pred={pred_lbl:<13} {conf:5.1f}% {us:5d}us {flag} {alert}")

        if args.delay > 0:
            time.sleep(args.delay)

    s.close()
    dt = time.time() - t_start

    # Podsumowanie
    print("\nPODSUMOWANIE LIVE DEMO\n")
    if total:
        print(f"Okien sklasyfikowanych: {total}")
        print(f"Zgodność (live accuracy): {correct}/{total} = "
              f"{correct/total*100:.1f}%")
        print(f"Alertów (wykrytych ataków): {alerts}")
        print(f"Czas: {dt:.1f} s ({total/dt:.1f} okien/s)")
        print("\nDokładność per klasa:")
        for cls in sorted(per_class_total):
            c = per_class_correct.get(cls, 0)
            t = per_class_total[cls]
            print(f"  {cls:<14}: {c}/{t} = {c/t*100:.0f}%")
    else:
        print("Brak odpowiedzi od ESP32 - sprawdzić IP, port i firmware.")

    # Zapis wyniku demo (materiał do pracy)
    if total:
        with open(os.path.join(OUTPUT_DIR, "live_demo_results.json"), "w") as f:
            json.dump({
                "total": total, "correct": correct,
                "live_accuracy": correct / total,
                "alerts": alerts, "seconds": dt,
                "per_class": {c: {"correct": per_class_correct.get(c, 0),
                                  "total": per_class_total[c]}
                              for c in per_class_total},
            }, f, indent=2, ensure_ascii=False)
        print("\nZapisano outputs/live_demo_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay okien Edge-IIoTset do ESP32")
    parser.add_argument("ip", help="Adres IP ESP32 (z Serial Monitora)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--delay", type=float, default=0.2,
                        help="Odstęp między oknami [s] (0.2 = ładne tempo demo)")
    parser.add_argument("--limit", type=int, default=200,
                        help="Ile okien wysłać (0 = wszystkie)")
    parser.add_argument("--attacks-only", action="store_true",
                        help="Wysyłaj tylko okna ataków (bez Normal)")
    parser.add_argument("--shuffle", action="store_true",
                        help="Losowa kolejność okien")
    parser.add_argument("--denormalize", action="store_true",
                        help="Odwróć StandardScaler z X_test_stats.npy")
    args = parser.parse_args()
    if args.limit == 0:
        args.limit = None
    main(args)
