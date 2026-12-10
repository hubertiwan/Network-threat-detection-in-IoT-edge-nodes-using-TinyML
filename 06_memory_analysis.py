"""
Analiza pamięci RAM + macierz wydajnościowa

Szacuje RAM na ESP32, generuje tabelę porównawczą, wykresy.
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUTPUT_DIR = "outputs"
ESP32_SRAM_KB = 520
ESP32_LIMIT_KB = 350   # dostępne dla TFLite po odjęciu RTOS/WiFi

with open(os.path.join(OUTPUT_DIR, "metadata_packet.json")) as f:
    meta = json.load(f)

def load_json(path):
    if os.path.exists(path):
        with open(path) as f: return json.load(f)
    return {}

comp = load_json(os.path.join(OUTPUT_DIR, "compression_results.json"))
cb = load_json(os.path.join(OUTPUT_DIR, "catboost_all_results.json"))
quant_mlp = comp.get('quantization', {}).get('MLP', {})
quant_cnn = comp.get('quantization', {}).get('1D_CNN', {})
prune_mlp = comp.get('pruning', {}).get('MLP', {})

def est_ram(file_bytes, arch):
    model_kb = file_bytes / 1024
    if arch == 'mlp':
        arena_kb = max(128 * 4 * 3 / 1024, 8)
    elif arch == 'cnn':
        arena_kb = max(64 * meta['window_size'] * 4 * 3 / 1024, 16)
    else:
        return model_kb * 1.5  # CatBoost
    return model_kb + arena_kb + 15 + 4  # model + arena + interpreter + stack

def fsize(name):
    p = os.path.join(OUTPUT_DIR, name)
    return os.path.getsize(p) if os.path.exists(p) else 0

# Buduj tabelę
print("\n\033[31mAnaliza pamięci i macierz wydajnościowa\033[0m\n")
records = []

# MLP warianty
mlp_map = {
    ('MLP_float32', 'MLP_float32.tflite', 'float32'),
    ('MLP_fp16', 'MLP_fp16.tflite', 'float16'),
    ('MLP_int8_dyn', 'MLP_int8_dynamic.tflite', 'int8_dynamic'),
    ('MLP_int8_full', 'MLP_int8_full.tflite', 'int8_full'),
    ('MLP_prune50', 'MLP_pruned_50.tflite', 'sparsity_50pct'),
    ('MLP_prune70', 'MLP_pruned_70.tflite', 'sparsity_70pct'),
    ('MLP_prune90', 'MLP_pruned_90.tflite', 'sparsity_90pct'),
}

for label, tfl_file, key in sorted(mlp_map):
    fb = fsize(tfl_file)
    sz = fb / 1024
    if key.startswith('sparsity'):
        r = prune_mlp.get(key, {})
    else:
        r = quant_mlp.get(key, {})
    ram = est_ram(fb, 'mlp')
    records.append({
        'Model': label, 'Arch': 'MLP',
        'Acc (%)': round(r.get('accuracy', 0) * 100, 2),
        'F1': round(r.get('f1_macro', 0), 4),
        'Rozmiar (KB)': round(sz, 1),
        'RAM (KB)': round(ram, 1),
        'ESP32': 'OK' if ram <= ESP32_LIMIT_KB else 'NOT OK',
    })

# CNN warianty
for label, tfl_file, key in [
    ('CNN_float32', '1D_CNN_float32.tflite', 'float32'),
    ('CNN_fp16', '1D_CNN_fp16.tflite', 'float16'),
    ('CNN_int8_dyn', '1D_CNN_int8_dynamic.tflite', 'int8_dynamic'),
    ('CNN_int8_full', '1D_CNN_int8_full.tflite', 'int8_full'),
]:
    fb = fsize(tfl_file)
    sz = fb / 1024
    r = quant_cnn.get(key, {})
    ram = est_ram(fb, 'cnn')
    records.append({
        'Model': label, 'Arch': '1D CNN',
        'Acc (%)': round(r.get('accuracy', 0) * 100, 2),
        'F1': round(r.get('f1_macro', 0), 4),
        'Rozmiar (KB)': round(sz, 1),
        'RAM (KB)': round(ram, 1),
        'ESP32': 'OK' if ram <= ESP32_LIMIT_KB else 'NOT OK',
    })

# CatBoost
for name, data in cb.items():
    sz = data.get('model_size_kb', 0)
    ram = sz * 1.5 + 500  # +500 KB runtime
    records.append({
        'Model': name, 'Arch': 'CatBoost',
        'Acc (%)': round(data.get('accuracy', 0) * 100, 2),
        'F1': round(data.get('f1_macro', 0), 4),
        'Rozmiar (KB)': round(sz, 1),
        'RAM (KB)': round(ram, 1),
        'ESP32': 'OK' if ram <= ESP32_LIMIT_KB else 'NOT OK',
    })

df = pd.DataFrame(records)
print("\n" + df.to_string(index=False))

csv_path = os.path.join(OUTPUT_DIR, "performance_matrix.csv")
df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"\nCSV: {csv_path}")

# Wykresy
colors = {'MLP': 'steelblue', '1D CNN': 'forestgreen', 'CatBoost': 'tomato'}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# RAM vs F1
ax = axes[0]
for arch in df['Arch'].unique():
    sub = df[df['Arch'] == arch]
    ax.scatter(sub['RAM (KB)'], sub['F1'], label=arch, color=colors.get(arch, 'gray'), s=80)
ax.axvline(x=ESP32_LIMIT_KB, color='red', ls='--', lw=1.5, label=f'Limit {ESP32_LIMIT_KB} KB')
ax.set_xlabel("RAM szacowany (KB)"); ax.set_ylabel("F1 macro")
ax.set_title("RAM vs F1"); ax.legend(); ax.grid(True, alpha=0.3)

# Rozmiar vs Accuracy
ax = axes[1]
for arch in df['Arch'].unique():
    sub = df[df['Arch'] == arch]
    ax.scatter(sub['Rozmiar (KB)'], sub['Acc (%)'], label=arch, color=colors.get(arch, 'gray'), s=80)
ax.axvline(x=ESP32_LIMIT_KB, color='red', ls='--', lw=1.5)
ax.set_xlabel("Rozmiar modelu (KB)"); ax.set_ylabel("Accuracy (%)")
ax.set_title("Rozmiar vs Accuracy"); ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig_memory_analysis.png"), dpi=150)
plt.close()

# Najlepszy model
fits = df[df['ESP32'] == '✓']
if len(fits) > 0:
    best = fits.loc[fits['F1'].idxmax()]
    print(f"\nNAJLEPSZY MODEL DLA ESP32:")
    print(f"  {best['Model']} — F1: {best['F1']}, Acc: {best['Acc (%)']}%, "
          f"Rozmiar: {best['Rozmiar (KB)']} KB, RAM: {best['RAM (KB)']} KB")
    print("\n")

print(f"\nWykres: {OUTPUT_DIR}/fig_memory_analysis.png")
