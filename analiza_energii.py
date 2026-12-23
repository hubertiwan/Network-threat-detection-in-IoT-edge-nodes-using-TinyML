"""
analiza_energii.py — tabele i wykresy z pomiarów energii (INA219 + ESP32)

Czyta katalogi zapisane przez pomiar_logger.py i liczy:

  Dla każdego modelu i scenariusza (OFF_IDLE, OFF_INFER, ON_IDLE, LIVE):
    średnia ± odchylenie standardowe z powtórzeń: prąd, napięcie, moc.

  Wielkości pochodne (każda liczona w KAŻDYM powtórzeniu osobno, potem
  średnia ± odchylenie):
    t_inf            — czas jednej inferencji [µs] (mierzony micros() na ESP32)
    E_inf_całk       = P(OFF_INFER) · t_inf          [µJ] — energia całej płytki
                       w czasie jednej inferencji
    E_inf_netto      = (P(OFF_INFER) − P(OFF_IDLE)) · t_inf   [µJ] — energia
                       ponad stan bezczynności (koszt samego obliczenia)
    P_WiFi           = P(ON_IDLE) − P(OFF_IDLE)      [mW] — koszt utrzymania
                       połączenia WiFi
    E_okno_netto     = (P(LIVE) − P̄(ON_IDLE)) · T / N_okien   [mJ] — energia
                       na jedno okno w pracy na żywo (odbiór TCP + inferencja
                       + odpowiedź), ponad stan "WiFi włączone, nic nie robi"
    E_godzina        = P(LIVE) · 3600 s               [J] — energia godziny pracy

  Jednostki: mW · µs = nJ, więc µJ = mW · µs / 1000;  mW · s = mJ.

UŻYCIE:
  python analiza_energii.py pomiary/mlp_2026* pomiary/cnn_2026* --out wyniki_energia
  (można podać wiele katalogów; serie tego samego modelu są łączone)

WYJŚCIE (katalog --out):
  scenariusze.csv, wielkosci_pochodne.csv     — liczby do pracy
  tabela_scenariusze.tex, tabela_energia.tex  — tabele LaTeX (booktabs)
  fig_moc_scenariusze.png                     — średnia moc w scenariuszach
  fig_przebieg_<seria>.png                    — przebieg mocy w czasie

WYMAGANIA: pip install pandas numpy matplotlib
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCENARIOS = ["OFF_IDLE", "OFF_INFER", "ON_IDLE", "LIVE"]
SCEN_PL = {"OFF_IDLE": "WiFi wył., bezczynność", "OFF_INFER": "WiFi wył., inferencje",
           "ON_IDLE": "WiFi wł., bezczynność", "LIVE": "IDS na żywo (test)",
           "IDS": "IDS (zwykła praca)"}
# Stała kolejność kolorów (paleta sprawdzona pod kątem daltonizmu)
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MODE_COLORS = {"OFF_IDLE": "#2a78d6", "OFF_INFER": "#eb6834", "ON_IDLE": "#1baf7a",
               "LIVE": "#eda100", "IDS": "#8a8984"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_runs(paths):
    frames = []
    for p in paths:
        f = os.path.join(p, "summary.csv")
        if not os.path.exists(f):
            print(f"(pomijam {p}: brak summary.csv)")
            continue
        df = pd.read_csv(f)
        if df.empty:
            continue
        df["run"] = os.path.basename(os.path.normpath(p))
        # numer powtórzenia = kolejne wystąpienie danej etykiety w serii
        df["rep"] = df.groupby("label").cumcount() + 1
        frames.append(df)
    if not frames:
        sys.exit("Brak danych. Podaj katalogi z summary.csv (z pomiar_logger.py).")
    return pd.concat(frames, ignore_index=True)


def scenario_table(df):
    rows = []
    for (model, label), g in df.groupby(["model", "label"]):
        r = {"model": model, "scenariusz": label, "n_powt": len(g)}
        for col in ["V", "I_mA", "P_mW", "I_max_mA"]:
            r[f"{col}_sr"] = g[col].mean()
            r[f"{col}_odch"] = g[col].std(ddof=1) if len(g) > 1 else 0.0
        if label in ("OFF_INFER", "LIVE"):
            r["t_inf_us_sr"] = g["t_inf_us"].mean()
            r["t_inf_us_odch"] = g["t_inf_us"].std(ddof=1) if len(g) > 1 else 0.0
            r["n_sr"] = g["n_inf"].mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    t["_o"] = t["scenariusz"].map(lambda s: order.get(s, 99))
    return t.sort_values(["model", "_o"]).drop(columns="_o").reset_index(drop=True)


def mean_sd(values):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, 0
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def derived_table(df):
    # Wielkości pochodne liczone parami w obrębie tego samego powtórzenia
    rows = []
    for model, gm in df.groupby("model"):
        e_tot, e_net, t_inf, p_wifi, e_win, e_hour, rate = [], [], [], [], [], [], []
        for (run, rep), g in gm.groupby(["run", "rep"]):
            s = {lab: g[g["label"] == lab].iloc[0] for lab in g["label"].unique()}
            if "OFF_INFER" in s:
                t = s["OFF_INFER"]["t_inf_us"]
                t_inf.append(t)
                e_tot.append(s["OFF_INFER"]["P_mW"] * t / 1000.0)
                if "OFF_IDLE" in s:
                    e_net.append((s["OFF_INFER"]["P_mW"] - s["OFF_IDLE"]["P_mW"]) * t / 1000.0)
            if "OFF_IDLE" in s and "ON_IDLE" in s:
                p_wifi.append(s["ON_IDLE"]["P_mW"] - s["OFF_IDLE"]["P_mW"])
        # LIVE porównujemy ze średnią ON_IDLE tego modelu (z wszystkich serii)
        p_on = gm[gm["label"] == "ON_IDLE"]["P_mW"].mean()
        for _, r in gm[gm["label"] == "LIVE"].iterrows():
            e_hour.append(r["P_mW"] * 3.6)               # mW * 3600 s = mJ -> /1000 = J
            if r["n_inf"] > 0:
                rate.append(r["n_inf"] / r["dur_s"])
                if not np.isnan(p_on):
                    e_win.append((r["P_mW"] - p_on) * r["dur_s"] / r["n_inf"])
        for name, unit, vals in [("t_inf", "µs", t_inf), ("E_inf_calk", "µJ", e_tot),
                                 ("E_inf_netto", "µJ", e_net), ("P_WiFi", "mW", p_wifi),
                                 ("okna_na_s", "1/s", rate), ("E_okno_netto", "mJ", e_win),
                                 ("E_godzina_LIVE", "J", e_hour)]:
            m, sd, n = mean_sd(vals)
            if n:
                rows.append({"model": model, "wielkosc": name, "jednostka": unit,
                             "srednia": m, "odch_std": sd, "n": n})
    return pd.DataFrame(rows)


def fmt(m, sd, digits):
    """Liczba w stylu polskim do LaTeX-a: przecinek dziesiętny jako {,}."""
    txt = f"{m:.{digits}f} $\\pm$ {sd:.{digits}f}"
    return txt.replace(".", "{,}")


def latex_tables(scen, der, outdir):
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Pobór prądu i mocy płytki ESP32 w scenariuszach pomiarowych (średnia $\pm$ odchylenie standardowe z powtórzeń)}",
             r"\label{tab:energia_scenariusze}", r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Scenariusz & $n$ & $U$ [V] & $I$ [mA] & $P$ [mW] \\", r"\midrule"]
    for _, r in scen.iterrows():
        lines.append(f"{r['model']} & {SCEN_PL.get(r['scenariusz'], r['scenariusz'])} & {r['n_powt']} & "
                     f"{fmt(r['V_sr'], r['V_odch'], 3)} & {fmt(r['I_mA_sr'], r['I_mA_odch'], 2)} & "
                     f"{fmt(r['P_mW_sr'], r['P_mW_odch'], 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(outdir, "tabela_scenariusze.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    names = {"t_inf": "Czas inferencji", "E_inf_calk": "Energia inferencji (całkowita)",
             "E_inf_netto": "Energia inferencji (netto)", "P_WiFi": "Moc utrzymania WiFi",
             "okna_na_s": "Okna na sekundę (LIVE)", "E_okno_netto": "Energia na okno (netto, LIVE)",
             "E_godzina_LIVE": "Energia godziny pracy IDS"}
    digits = {"µs": 1, "µJ": 2, "mW": 1, "1/s": 2, "mJ": 3, "J": 0}
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Wielkości energetyczne wyznaczone z pomiarów (średnia $\pm$ odchylenie standardowe)}",
             r"\label{tab:energia_pochodne}", r"\begin{tabular}{llrr}", r"\toprule",
             r"Model & Wielkość & Wartość & $n$ \\", r"\midrule"]
    for _, r in der.iterrows():
        unit = r["jednostka"].replace("µ", r"$\mu$")
        lines.append(f"{r['model']} & {names.get(r['wielkosc'], r['wielkosc'])} [{unit}] & "
                     f"{fmt(r['srednia'], r['odch_std'], digits.get(r['jednostka'], 2))} & {r['n']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(outdir, "tabela_energia.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_scenarios(scen, outdir):
    models = list(scen["model"].unique())
    present = [s for s in SCENARIOS if s in set(scen["scenariusz"])]
    x = np.arange(len(present))
    w = 0.8 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    for k, m in enumerate(models):
        sub = scen[scen["model"] == m].set_index("scenariusz")
        vals = [sub.loc[s, "P_mW_sr"] if s in sub.index else np.nan for s in present]
        errs = [sub.loc[s, "P_mW_odch"] if s in sub.index else 0 for s in present]
        pos = x - 0.4 + w * (k + 0.5)
        bars = ax.bar(pos, vals, w * 0.92, yerr=errs, color=MODEL_COLORS[k % 4],
                      error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3}, label=m)
        for b, v, e in zip(bars, vals, errs):
            if not np.isnan(v):
                ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v + e),
                            xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [SCEN_PL[s] for s in present])
    ax.set_ylabel("Średnia moc płytki [mW]", color=INK2)
    ax.set_title("Moc pobierana przez ESP32 w scenariuszach pomiarowych", color=INK, fontsize=11, loc="left")
    style_axes(ax)
    if len(models) > 1:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path = os.path.join(outdir, "fig_moc_scenariusze.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_trace(run_dir, outdir):
    f = os.path.join(run_dir, "pwr.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    if d.empty:
        return None
    t = d["pc_time"] - d["pc_time"].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=200)
    ax.plot(t, d["P_mW"], color="#b9b8b3", linewidth=0.8, zorder=1)
    for mode, g in d.groupby("mode"):
        tt = g["pc_time"] - d["pc_time"].iloc[0]
        ax.scatter(tt, g["P_mW"], s=4, color=MODE_COLORS.get(mode, "#8a8984"),
                   label=SCEN_PL.get(mode, mode), zorder=2)
    ax.set_xlabel("Czas od początku zapisu [s]", color=INK2)
    ax.set_ylabel("Moc [mW] (średnie z 200 ms)", color=INK2)
    name = os.path.basename(os.path.normpath(run_dir))
    ax.set_title(f"Przebieg mocy — {name}", color=INK, fontsize=11, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8, markerscale=3, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    path = os.path.join(outdir, f"fig_przebieg_{name}.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description="Analiza pomiarów energii ESP32")
    ap.add_argument("runs", nargs="+", help="katalogi serii (z pomiar_logger.py), można używać *")
    ap.add_argument("--out", default="wyniki_energia")
    args = ap.parse_args()
    paths = []
    for p in args.runs:
        paths += sorted(glob.glob(p)) if any(ch in p for ch in "*?[") else [p]
    os.makedirs(args.out, exist_ok=True)

    df = load_runs(paths)
    scen = scenario_table(df)
    der = derived_table(df)
    scen.to_csv(os.path.join(args.out, "scenariusze.csv"), index=False, float_format="%.4f")
    der.to_csv(os.path.join(args.out, "wielkosci_pochodne.csv"), index=False, float_format="%.4f")
    latex_tables(scen, der, args.out)
    plot_scenarios(scen, args.out)
    for p in paths:
        plot_trace(p, args.out)

    pd.set_option("display.width", 140)
    print("\n=== Scenariusze (średnia z powtórzeń) ===")
    print(scen[["model", "scenariusz", "n_powt", "V_sr", "I_mA_sr", "I_mA_odch", "P_mW_sr", "P_mW_odch"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n=== Wielkości pochodne ===")
    print(der.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nZapisano w: {args.out}/")


if __name__ == "__main__":
    main()
