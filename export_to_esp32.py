"""
Eksport modelu TFLite do plików C dla ESP32

Generuje pliki nagłówkowe .h gotowe do wklejenia do projektu Arduino:
  - model_data.h   (model jako tablica bajtów)
  - scaler_data.h   (parametry normalizacji StandardScaler)
  - class_names.h   (nazwy 15 klas)
  - test_sample.h   (przykładowa próbka do walidacji Python vs ESP32)

Użycie: python export_to_esp32.py

Domyślnie eksportuje MLP INT8 full (dynamic nie działa na ESP32). Żeby eksportować CNN, zmień MODEL_FILE.
"""
import os
import json
import numpy as np

OUTPUT_DIR = "outputs"
ESP32_DIR = "esp32_export"
os.makedirs(ESP32_DIR, exist_ok=True)

# Wybór modelu
# MLP INT8 dynamic - najmniejszy dobry model (18.5 KB, F1=0.993)
MODEL_FILE = "MLP_int8_full.tflite"   # INT8 FULL: tylko taki działa na TFLite Micro (dynamic ma wejście float32)
USE_SEQUENCE = False   # False dla MLP (cechy statystyczne), True dla CNN (sekwencja)

# Dla CNN odkomentować:
#MODEL_FILE = "1D_CNN_int8_full.tflite"
#USE_SEQUENCE = True

print("=" * 70)
print(f"\033[31mEksport modelu do ESP32: {MODEL_FILE}\033[0m")
print("=" * 70)

# 1. Model -> tablica C
model_path = os.path.join(OUTPUT_DIR, MODEL_FILE)
if not os.path.exists(model_path):
    print(f"Brak pliku: {model_path}")
    print("Uruchomić najpierw 05_quantization_pruning.py")
    exit(1)

with open(model_path, 'rb') as f:
    model_bytes = f.read()

with open(os.path.join(ESP32_DIR, "model_data.h"), 'w') as f:
    f.write("// Auto-generated model data\n")
    f.write("#ifndef MODEL_DATA_H\n#define MODEL_DATA_H\n\n")
    f.write(f"// Model: {MODEL_FILE}\n")
    f.write(f"// Size: {len(model_bytes)} bytes\n\n")
    f.write("alignas(8) const unsigned char model_data[] = {\n  ")
    for i, b in enumerate(model_bytes):
        f.write(f"0x{b:02x}, ")
        if (i + 1) % 12 == 0:
            f.write("\n  ")
    f.write("\n};\n\n")
    f.write(f"const unsigned int model_data_len = {len(model_bytes)};\n\n")
    f.write("#endif\n")

print(f"model_data.h — {len(model_bytes)} bajtów")

# 2. Parametry scalera -> tablica C
with open(os.path.join(OUTPUT_DIR, "scaler_params.json")) as f:
    scaler = json.load(f)

with open(os.path.join(ESP32_DIR, "scaler_data.h"), 'w') as f:
    f.write("// Auto-generated scaler parameters (StandardScaler)\n")
    f.write("#ifndef SCALER_DATA_H\n#define SCALER_DATA_H\n\n")

    if USE_SEQUENCE:
        # Cechy sekwencyjne (dla CNN) - 10 cech per pakiet
        seq_mean = scaler['seq_mean']
        seq_scale = scaler['seq_scale']
        f.write(f"const int N_SEQ_FEATURES = {len(seq_mean)};\n\n")
        f.write("const float seq_mean[] = {\n  ")
        f.write(", ".join(f"{v:.6f}f" for v in seq_mean))
        f.write("\n};\n\n")
        f.write("const float seq_scale[] = {\n  ")
        f.write(", ".join(f"{v:.6f}f" for v in seq_scale))
        f.write("\n};\n\n")
    else:
        # Cechy statystyczne (dla MLP) - 20 cech
        stats_mean = scaler['stats_mean']
        stats_scale = scaler['stats_scale']
        f.write(f"const int N_STAT_FEATURES = {len(stats_mean)};\n\n")
        f.write("const float stats_mean[] = {\n  ")
        f.write(", ".join(f"{v:.6f}f" for v in stats_mean))
        f.write("\n};\n\n")
        f.write("const float stats_scale[] = {\n  ")
        f.write(", ".join(f"{v:.6f}f" for v in stats_scale))
        f.write("\n};\n\n")

    f.write("#endif\n")

n_feats = len(scaler['seq_mean']) if USE_SEQUENCE else len(scaler['stats_mean'])
print(f"scaler_data.h - {n_feats} cech")

# 3. Nazwy klas -> tablica C
with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
    meta = json.load(f)

class_names = meta['class_names']
with open(os.path.join(ESP32_DIR, "class_names.h"), 'w') as f:
    f.write("// Auto-generated class names\n")
    f.write("#ifndef CLASS_NAMES_H\n#define CLASS_NAMES_H\n\n")
    f.write(f"const int N_CLASSES = {len(class_names)};\n\n")
    f.write("const char* class_names[] = {\n")
    for name in class_names:
        f.write(f'  "{name}",\n')
    f.write("};\n\n")
    f.write("#endif\n")

print(f"class_names.h — {len(class_names)} klas")

# 4. Przykładowa próbka do walidacj
''' Bierze pierwszą próbkę testową i zapisuje:
   - surowe cechy (przed normalizacją) - do wpisania na ESP32
   - oczekiwaną predykcję z Pythona - do porównania'''

if USE_SEQUENCE:
    X_test = np.load(os.path.join(OUTPUT_DIR, "X_test_seq.npy"))
else:
    X_test = np.load(os.path.join(OUTPUT_DIR, "X_test_stats.npy"))

y_test = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

# Odwrócenie normalizacji żeby dostać surowe wartości
if USE_SEQUENCE:
    seq_mean = np.array(scaler['seq_mean'])
    seq_scale = np.array(scaler['seq_scale'])
    sample_raw = X_test[0] * seq_scale + seq_mean  # (32, 10)
else:
    stats_mean = np.array(scaler['stats_mean'])
    stats_scale = np.array(scaler['stats_scale'])
    sample_raw = X_test[0] * stats_scale + stats_mean  # (20,)

# Predykcja Pythona na tej próbce (do porównania z ESP32)
import tensorflow as tf
interp = tf.lite.Interpreter(model_path=model_path)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]

x = X_test[0:1].astype(np.float32)
if inp['dtype'] == np.int8:
    s, z = inp['quantization']
    x = (x / s + z).astype(np.int8)
interp.set_tensor(inp['index'], x)
interp.invoke()
o = interp.get_tensor(out['index'])
if out['dtype'] == np.int8:
    s, z = out['quantization']
    o = (o.astype(np.float32) - z) * s
python_pred = int(np.argmax(o))

with open(os.path.join(ESP32_DIR, "test_sample.h"), 'w') as f:
    f.write("// Auto-generated test sample for validation\n")
    f.write("#ifndef TEST_SAMPLE_H\n#define TEST_SAMPLE_H\n\n")
    f.write(f"// Oczekiwana predykcja (z Pythona): {class_names[python_pred]} (klasa {python_pred})\n")
    f.write(f"// Prawdziwa etykieta: {class_names[y_test[0]]} (klasa {y_test[0]})\n\n")

    if USE_SEQUENCE:
        f.write(f"// Surowa sekwencja 32 pakietów x 10 cech (przed normalizacja)\n")
        f.write(f"const float test_sample[32][10] = {{\n")
        for pkt in sample_raw:
            f.write("  {" + ", ".join(f"{v:.4f}f" for v in pkt) + "},\n")
        f.write("};\n\n")
    else:
        f.write(f"// Surowe 20 cech statystycznych (przed normalizacja)\n")
        f.write("const float test_sample[20] = {\n  ")
        f.write(", ".join(f"{v:.4f}f" for v in sample_raw))
        f.write("\n};\n\n")

    f.write(f"const int expected_class = {python_pred};\n")
    f.write(f'const char* expected_name = "{class_names[python_pred]}";\n\n')
    f.write("#endif\n")

print(f"test_sample.h — próbka testowa")
print(f"  Oczekiwana predykcja: {class_names[python_pred]} (klasa {python_pred})")

# Podsumowanie
print(f"\n\033[31mEKSPORT ZAKOŃCZONY\033[0m\n")
print(f"Pliki w katalogu: {ESP32_DIR}/")
print(f"  model_data.h   - model {len(model_bytes)} bajtów")
print(f"  scaler_data.h   - {n_feats} parametrów normalizacji")
print(f"  class_names.h   - {len(class_names)} klas")
print(f"  test_sample.h   - próbka do walidacji")
print(f"\nNastępny krok:")
print(f"  1. Skopiować wszystkie 4 pliki .h do katalogu projektu Arduino")
print(f"  2. Wgrać firmware podstawowy (test modelu)")
print(f"  3. Sprawdźić czy ESP32 przewiduje: {class_names[python_pred]}")
