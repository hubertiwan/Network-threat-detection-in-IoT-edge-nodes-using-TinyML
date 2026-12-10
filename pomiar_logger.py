"""
pomiar_logger.py — zapis i automatyzacja pomiarów energii ESP32 (INA219)

Para do firmware IDS_ESP32_FINAL.ino.

CO ROBI:
  1. Otwiera port szeregowy ESP32 i zapisuje WSZYSTKIE linie z czasem z laptopa
     do katalogu pomiary/<nazwa>_<data>/:
        raw.log      — wszystko, co przyszło (kopia bezpieczeństwa)
        pwr.csv      — linie PWR (moc co 200 ms) -> wykres przebiegu
        summary.csv  — linie SUM (wynik każdego testu) -> tabela do pracy
        env.csv      — linie ENV (temperatura, wilgotność)
        ids.csv      — linie IDS (każde sklasyfikowane okno)
        live_preds.csv — (test --live) predykcja vs prawdziwa etykieta
  2. Opcjonalnie sam prowadzi pomiar:
        --seq R S     wysyła do ESP32 "seq R S" (R powtórzeń po S sekund:
                      OFF_IDLE, OFF_INFER, ON_IDLE) i czeka na koniec,
        --live        R razy: "livetest S" + wysyłanie okien przez TCP
                      z zadaną częstotliwością (IDS pracuje na żywo).
  3. Bez --seq i --live działa jak Serial Monitor: to, co wpiszesz i
     zatwierdzisz Enterem, idzie do ESP32 (np. "status", "bench 1000").

UŻYCIE (Windows: python, port np. COM5; Linux/macOS: /dev/ttyUSB0):
  python pomiar_logger.py --port COM5 --name test
  python pomiar_logger.py --port COM5 --name mlp --seq 5 30
  python pomiar_logger.py --port COM5 --name mlp_live --live --ip 192.168.1.42 --reps 5 --seconds 60 --rate 5
  python pomiar_logger.py --port COM5 --name mlp_all --seq 5 30 --live --ip 192.168.1.42

WYMAGANIA: pip install pyserial numpy
  Zamknij Serial Monitor w Arduino IDE — port może mieć tylko jeden program.

"""
import argparse
import csv
import json
import os
import queue
import socket
import sys
import threading
import time
from datetime import datetime

try:
    import serial  # pyserial
except ImportError:
    print("Brak pyserial. Zainstaluj: pip install pyserial")
    sys.exit(1)

import numpy as np

# Nagłówki plików CSV (muszą odpowiadać formatowi linii w firmware)
PWR_COLS = ["pc_time", "esp_ms", "mode", "n", "V", "I_mA", "Imax_mA", "P_mW"]
ENV_COLS = ["pc_time", "esp_ms", "T_C", "RH_pct", "status"]
IDS_COLS = ["pc_time", "esp_ms", "klasa", "pewnosc_pct", "czas_us", "alert"]
SUM_COLS = ["pc_time", "label", "model", "wifi", "sleep", "dur_s", "n_samples",
            "V", "I_mA", "I_std_mA", "I_max_mA", "P_mW", "n_inf", "t_inf_us", "E_mJ"]


class EspLogger:
    # Czyta port szeregowy w osobnym wątku i rozdziela linie do plików

    def __init__(self, port, baud, outdir, verbose=False):
        self.outdir = outdir
        self.verbose = verbose
        os.makedirs(outdir, exist_ok=True)
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.raw = open(os.path.join(outdir, "raw.log"), "a", encoding="utf-8")
        self.writers = {}
        self.files = []
        for tag, cols, name in [("PWR", PWR_COLS, "pwr.csv"), ("ENV", ENV_COLS, "env.csv"),
                                ("IDS", IDS_COLS, "ids.csv"), ("SUM", SUM_COLS, "summary.csv")]:
            path = os.path.join(outdir, name)
            new = not os.path.exists(path)
            f = open(path, "a", newline="", encoding="utf-8")
            w = csv.writer(f)
            if new:
                w.writerow(cols)
            self.writers[tag] = (w, f, len(cols))
            self.files.append(f)
        self.events = queue.Queue()   # linie EVT i SUM dla kodu, który czeka
        self.ready = threading.Event()   # ESP32 skończył start ("# Gotowe")
        self.stop = threading.Event()
        self.last_pwr = None
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def send(self, cmd):
        #Wysyła komendę do ESP32 (zakończoną nową linią)
        with self.lock:
            self.ser.write((cmd.strip() + "\n").encode())
        self._log(f">>> {cmd.strip()}")

    def _log(self, text):
        t = time.time()
        self.raw.write(f"{t:.3f}\t{text}\n")
        self.raw.flush()

    def _reader(self):
        buf = b""
        while not self.stop.is_set():
            try:
                chunk = self.ser.read(256)
            except serial.SerialException as e:
                print(f"\n[BŁĄD portu] {e}")
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    self.handle_line(text, time.time())

    def handle_line(self, text, t):
        self.raw.write(f"{t:.3f}\t{text}\n")
        tag = text.split(",", 1)[0]
        if tag in self.writers:
            w, f, ncols = self.writers[tag]
            parts = text.split(",")[1:]
            if len(parts) == ncols - 1:    # kompletna linia
                w.writerow([f"{t:.3f}"] + parts)
                f.flush()
            else:
                self.raw.write(f"{t:.3f}\t# (niekompletna linia {tag}, pominięta w CSV)\n")
        if text.startswith("# Gotowe"):
            self.ready.set()
        if tag == "PWR":
            self.last_pwr = text
            if self.verbose:
                print(text)
        else:
            print(text)
        if tag in ("EVT", "SUM"):
            self.events.put(text)

    def wait_for(self, prefix, timeout, contains=""):
        #Czeka na linię EVT/SUM zaczynającą się od prefix (i zawierającą 'contains'). Inne linie z kolejki są pomijane. Zwraca linię albo None
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self.events.get(timeout=0.5)
            except queue.Empty:
                continue
            if line.startswith(prefix) and contains in line:
                return line
        return None

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        self.ser.close()
        for f in self.files:
            f.close()
        self.raw.close()

# Dane do testu na żywo (okna z Edge-IIoTset, cechy surowe)
def load_windows(data_dir):
    # Zwraca (X_surowe, y, nazwy_klas). Normalizację robi ESP32
    y = np.load(os.path.join(data_dir, "y_test.npy"))
    raw_path = os.path.join(data_dir, "X_test_stats_RAW.npy")
    if os.path.exists(raw_path):
        X = np.load(raw_path).astype(np.float32)
    else:
        # Odwrócenie StandardScaler: x = z * odchylenie + średnia
        X_norm = np.load(os.path.join(data_dir, "X_test_stats.npy")).astype(np.float32)
        with open(os.path.join(data_dir, "scaler_params.json")) as f:
            sc = json.load(f)
        mean = np.array(sc.get("stats_mean", sc.get("mean")), dtype=np.float32)
        scale = np.array(sc.get("stats_scale", sc.get("scale")), dtype=np.float32)
        X = X_norm * scale + mean
        print("(brak X_test_stats_RAW.npy — odwracam StandardScaler ze scaler_params.json)")
    with open(os.path.join(data_dir, "metadata_packet.json")) as f:
        names = json.load(f)["class_names"]
    return X, y, names


class TcpStreamer:
    # Wysyła okna do IDS na ESP32 i zbiera odpowiedzi PRED w osobnym wątku

    def __init__(self, ip, port, X, y, names, outdir):
        self.X, self.y, self.names = X, y, names
        self.sock = socket.create_connection((ip, port), timeout=10)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sent = []         # indeksy wysłanych okien (kolejność)
        self.preds = []           # odpowiedzi w tej samej kolejności
        self.stop = threading.Event()
        path = os.path.join(outdir, "live_preds.csv")
        new = not os.path.exists(path)
        self.pf = open(path, "a", newline="", encoding="utf-8")
        self.pw = csv.writer(self.pf)
        if new:
            self.pw.writerow(["pc_time", "rep", "idx", "prawdziwa", "pred", "pewnosc_pct", "czas_us", "zgodne"])
        self.rep = 0
        self.rx = threading.Thread(target=self._receiver, daemon=True)
        self.rx.start()

    def _receiver(self):
        buf = ""
        self.sock.settimeout(0.5)
        while not self.stop.is_set():
            try:
                data = self.sock.recv(1024)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break
            buf += data.decode(errors="ignore")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                parts = line.strip().split(",")
                if len(parts) >= 4 and parts[0] == "PRED":
                    k = len(self.preds)
                    self.preds.append(parts[1])
                    if k < len(self.sent):
                        i = self.sent[k]
                        true = self.names[int(self.y[i])]
                        self.pw.writerow([f"{time.time():.3f}", self.rep, i, true, parts[1],
                                          parts[2], parts[3], int(true == parts[1])])
                        self.pf.flush()

    def stream(self, duration_s, rate_hz, start_idx):
        # Wysyła okna przez duration_s sekund z częstotliwością rate_hz
        period = 1.0 / rate_hz
        t_next = time.time()
        end = time.time() + duration_s
        i = start_idx
        while time.time() < end:
            idx = i % len(self.X)
            line = ",".join(f"{v:.6f}" for v in self.X[idx]) + "\n"
            self.sent.append(idx)
            self.sock.sendall(line.encode())
            i += 1
            t_next += period
            delay = t_next - time.time()
            if delay > 0:
                time.sleep(delay)
        return i

    def close(self):
        self.stop.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self.rx.join(timeout=2)
        self.pf.close()


def wait_for_boot(log, timeout=40):
    #Otwarcie portu zwykle resetuje ESP32 (linia DTR) - czekamy na koniec startu: test modelu, bench 1000 inferencji i łączenie z WiFi."""
    print(f"Czekanie do {timeout} s na start ESP32 (linia '# Gotowe')...")
    if log.ready.wait(timeout):
        time.sleep(0.5)
        return True
    print("(nie ma '# Gotowe' - kontynuuję; jeśli ESP32 już działał, to normalne)")
    return False


def run_seq(log, reps, seconds):
    log.send(f"seq {reps} {seconds}")
    # 3 testy na powtórzenie, każdy seconds + 2 s odczekania, plus łączenie WiFi
    budget = reps * (3 * (seconds + 2) + 40) + 60
    log.wait_for("EVT", 5, contains=",SEQ_START")
    print(f"Sekwencja trwa ok. {reps * 3 * (seconds + 2) / 60:.1f} min. Przerwanie: Ctrl+C")
    end = time.time() + budget
    while time.time() < end:
        line = log.wait_for("EVT", 5, contains=",SEQ_DONE")
        if line:
            print("Sekwencja zakończona.")
            return True
    print("Przekroczono czas oczekiwania na SEQ_DONE.")
    return False


def run_live(log, ip, port, reps, seconds, rate, data_dir):
    X, y, names = load_windows(data_dir)
    print(f"Test na żywo: {reps} x {seconds} s, {rate} okien/s -> {ip}:{port}")
    st = TcpStreamer(ip, port, X, y, names, log.outdir)
    idx = 0
    try:
        for r in range(1, reps + 1):
            st.rep = r
            log.send(f"livetest {seconds}")
            if log.wait_for("EVT", 10, contains="TEST_START,LIVE") is None:
                print("ESP32 nie potwierdził startu testu (czy WiFi jest włączone?)")
                break
            # 2 s odczekania w firmware + czas testu + 1 s zapasu
            idx = st.stream(seconds + 3, rate, idx)
            if log.wait_for("SUM,LIVE", 15) is None:
                print("Brak linii SUM,LIVE — sprawdź raw.log")
            time.sleep(2)
    finally:
        time.sleep(1)
        st.close()
    ok = sum(1 for k, p in enumerate(st.preds[:len(st.sent)]) if names[int(y[st.sent[k]])] == p)
    if st.preds:
        print(f"Zgodność live: {ok}/{len(st.preds)} = {ok / len(st.preds) * 100:.1f}%")


def interactive(log):
    print("Tryb monitora: wpisuj komendy dla ESP32 (help, status, bench 1000...). Wyjście: Ctrl+C")
    while True:
        cmd = input()
        if cmd.strip():
            log.send(cmd)


def main():
    ap = argparse.ArgumentParser(description="Logger pomiarów energii ESP32 + INA219")
    ap.add_argument("--port", required=True, help="port szeregowy, np. COM5 albo /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--name", default="pomiar", help="nazwa serii (np. mlp, cnn)")
    ap.add_argument("--outroot", default="pomiary", help="katalog na wyniki")
    ap.add_argument("--seq", nargs=2, type=int, metavar=("POWT", "SEK"),
                    help="sekwencja automatyczna: liczba powtórzeń i sekundy na test")
    ap.add_argument("--live", action="store_true", help="test IDS na żywo (wymaga --ip)")
    ap.add_argument("--ip", help="adres IP ESP32 (z linii EVT,WIFI_ON)")
    ap.add_argument("--port-tcp", dest="port_tcp", type=int, default=5000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--rate", type=float, default=5.0, help="okien na sekundę w teście live")
    ap.add_argument("--data", default="outputs", help="katalog z y_test.npy, X_test_stats(_RAW).npy")
    ap.add_argument("--no-wait", action="store_true", help="nie czekaj na restart ESP32")
    ap.add_argument("--verbose", action="store_true", help="pokazuj też linie PWR")
    args = ap.parse_args()
    if args.live and not args.ip:
        ap.error("--live wymaga --ip")

    outdir = os.path.join(args.outroot, f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}")
    log = EspLogger(args.port, args.baud, outdir, verbose=args.verbose)
    print(f"Zapis do: {outdir}")
    try:
        if not args.no_wait:
            wait_for_boot(log)
        if args.seq:
            run_seq(log, args.seq[0], args.seq[1])
        if args.live:
            run_live(log, args.ip, args.port_tcp, args.reps, args.seconds, args.rate, args.data)
        if not args.seq and not args.live:
            interactive(log)
        time.sleep(1)
    except KeyboardInterrupt:
        print("\nPrzerwano (Ctrl+C). Wysyłam 'x' do ESP32, żeby przerwał test.")
        try:
            log.send("x")
        except Exception:
            pass
    finally:
        log.close()
        print(f"Pliki w: {outdir}")


if __name__ == "__main__":
    main()
