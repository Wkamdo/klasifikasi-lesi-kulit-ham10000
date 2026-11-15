# =============================================================================
#  SEL 7 — VISUALISASI LENGKAP UNTUK BAB IV
# =============================================================================
# @title SEL 7 — Grafik & tabel untuk Bab IV
# @markdown Menghasilkan SEMUA gambar yang dibutuhkan Bab IV dari hasil 45 run.
# @markdown
# @markdown Daftar keluaran (semua tersimpan di folder `figures/`):
# @markdown  1.  kurva_pelatihan_S1..S5.png       — akurasi & loss per epoch
# @markdown  2.  kurva_macro_f1_S1..S5.png       — macro F1 validasi per epoch
# @markdown  3.  boxplot_macro_f1_per_skenario.png
# @markdown  4.  bar_mean_sd_macro_f1.png        — mean +- SD (untuk Tabel 3.12)
# @markdown  5.  heatmap_macro_f1_5x9.png        — matriks skenario x seed
# @markdown  6.  confusion_matrix_S1..S5.png     — per skenario (dinormalisasi)
# @markdown  7.  confusion_matrix_gabungan.png
# @markdown  8.  per_kelas_f1.png                — F1 tiap kelas per skenario
# @markdown  9.  recall_kelas_minoritas.png      — DF & VASC lintas skenario
# @markdown 10.  durasi_pelatihan.png
# @markdown 11.  ringkasan_uji_statistik.png     — p-value & ambang Holm
# @markdown 12.  tabel_hasil.csv                 — tabel mentah untuk Bab IV

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150,
                     "font.size": 10, "axes.titlesize": 11})

DIR_FIGS2 = os.path.join(DRIVE_ROOT, "figures")
os.makedirs(DIR_FIGS2, exist_ok=True)
SKENARIO_ORDER = ["S1", "S2", "S3", "S4", "S5"]
WARNA = {"S1": "#4C72B0", "S2": "#DD8452", "S3": "#55A868",
         "S4": "#C44E52", "S5": "#8172B3"}

print("=" * 76)
print("SEL 7 — MEMBUAT GRAFIK UNTUK BAB IV")
print("=" * 76)

# --- 7.1 Kumpulkan data -------------------------------------------------------
data = {}
for sid in SKENARIO_ORDER:
    for sd in SEEDS:
        p = os.path.join(DIR_RESULTS, sid, f"seed_{sd}", "hasil.json")
        if os.path.exists(p):
            h = json.load(open(p))
            if "val_macro_f1_terbaik" in h:
                data.setdefault(sid, {})[sd] = h

n_ada = sum(len(v) for v in data.values())
print(f"hasil terbaca: {n_ada} run")
if n_ada == 0:
    raise SystemExit("Belum ada hasil. Jalankan SEL 4 dulu.")

M = np.full((len(SKENARIO_ORDER), len(SEEDS)), np.nan)
for k, sid in enumerate(SKENARIO_ORDER):
    for j, sd in enumerate(SEEDS):
        if sid in data and sd in data[sid]:
            M[k, j] = data[sid][sd]["val_macro_f1_terbaik"]

# --- 7.2 Riwayat per epoch (kalau history.csv ada) ---------------------------
def baca_history(sid, sd):
    p = os.path.join(DIR_RESULTS, sid, f"seed_{sd}", "history.csv")
    if not os.path.exists(p):
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None

ada_hist = any(baca_history(s, d) is not None
               for s in SKENARIO_ORDER for d in SEEDS)
print("riwayat per epoch tersedia:", ada_hist)

def boxplot_kompat(ax, data, **kw):
    """ax.boxplot dengan label yang kompatibel matplotlib lama & baru.

    matplotlib >= 3.9 mengganti argumen `labels=` menjadi `tick_labels=`.
    Helper ini mencoba keduanya supaya skrip jalan di Colab versi apa pun.
    """
    labels = kw.pop("labels", None)
    try:
        return ax.boxplot(data, tick_labels=labels, **kw)      # mpl >= 3.9
    except TypeError:
        return ax.boxplot(data, labels=labels, **kw)           # mpl < 3.9


gambar = []

# --- 7.3 (1&2) Kurva pelatihan per skenario ----------------------------------
if ada_hist:
    print("\n[1-2] Kurva pelatihan per skenario...")
    for sid in SKENARIO_ORDER:
        hs = {sd: baca_history(sid, sd) for sd in SEEDS}
        hs = {k: v for k, v in hs.items() if v is not None}
        if not hs:
            continue

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

        # (a) macro F1 validasi
        ax = axes[0]
        for sd, h in hs.items():
            if "val_macro_f1" in h.columns:
                ax.plot(h.index + 1, h["val_macro_f1"], lw=1.2, alpha=0.85,
                        label=f"seed {sd}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro F1 (validasi)")
        ax.set_title(f"{sid} — Macro F1 validasi per epoch")
        if len(hs) <= 4:
            ax.legend(fontsize=7)

        # (b) akurasi
        ax = axes[1]
        for sd, h in hs.items():
            if "accuracy" in h.columns:
                ax.plot(h.index + 1, h["accuracy"], lw=1.0, alpha=0.7)
            if "val_accuracy" in h.columns:
                ax.plot(h.index + 1, h["val_accuracy"], lw=1.4, ls="--", alpha=0.9)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Akurasi")
        ax.set_title(f"{sid} — akurasi (garis penuh: latih, putus: validasi)")

        # (c) loss
        ax = axes[2]
        for sd, h in hs.items():
            if "loss" in h.columns:
                ax.plot(h.index + 1, h["loss"], lw=1.0, alpha=0.7)
            if "val_loss" in h.columns:
                ax.plot(h.index + 1, h["val_loss"], lw=1.4, ls="--", alpha=0.9)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"{sid} — loss (garis penuh: latih, putus: validasi)")

        plt.tight_layout()
        p = os.path.join(DIR_FIGS2, f"kurva_pelatihan_{sid}.png")
        plt.savefig(p, bbox_inches="tight")
        plt.close()
        gambar.append(p)
        print(f"   {os.path.basename(p)}")

# --- 7.4 (3) Boxplot per skenario --------------------------------------------
print("\n[3] Boxplot macro F1 per skenario...")
fig, ax = plt.subplots(figsize=(9, 5.5))
vals = [M[k][~np.isnan(M[k])] for k in range(len(SKENARIO_ORDER))]
bp = boxplot_kompat(ax, vals, labels=SKENARIO_ORDER, patch_artist=True,
                    widths=0.6, medianprops=dict(color="black", lw=2))
for patch, sid in zip(bp["boxes"], SKENARIO_ORDER):
    patch.set_facecolor(WARNA[sid])
    patch.set_alpha(0.75)
# titik per seed
for k, sid in enumerate(SKENARIO_ORDER):
    v = M[k][~np.isnan(M[k])]
    x = np.random.default_rng(k).normal(k + 1, 0.055, len(v))
    ax.scatter(x, v, s=28, color="black", alpha=0.65, zorder=3)
ax.set_ylabel("Macro F1 (validasi)")
ax.set_xlabel("Skenario")
ax.set_title("Sebaran macro F1 validasi per skenario\n(titik = tiap seed)")
plt.tight_layout()
p = os.path.join(DIR_FIGS2, "boxplot_macro_f1_per_skenario.png")
plt.savefig(p, bbox_inches="tight"); plt.close()
gambar.append(p); print("   ", os.path.basename(p))

# --- 7.5 (4) Bar mean +- SD --------------------------------------------------
print("\n[4] Bar mean +- SD...")
fig, ax = plt.subplots(figsize=(9, 5.5))
mean = np.nanmean(M, axis=1)
sd = np.nanstd(M, axis=1, ddof=1)
bars = ax.bar(SKENARIO_ORDER, mean, yerr=sd, capsize=7,
              color=[WARNA[s] for s in SKENARIO_ORDER], alpha=0.85,
              error_kw=dict(ecolor="black", lw=1.6))
for b, m, s in zip(bars, mean, sd):
    ax.text(b.get_x() + b.get_width() / 2, m + s + 0.006,
            f"{m:.4f}\n±{s:.4f}", ha="center", fontsize=9)
ax.set_ylabel("Macro F1 (validasi)")
ax.set_xlabel("Skenario")
ax.set_title("Rata-rata ± simpangan baku macro F1\n(9 seed per skenario)")
ax.set_ylim(0, max(0.05, float(np.nanmax(mean + sd)) * 1.25))
plt.tight_layout()
p = os.path.join(DIR_FIGS2, "bar_mean_sd_macro_f1.png")
plt.savefig(p, bbox_inches="tight"); plt.close()
gambar.append(p); print("   ", os.path.basename(p))

# --- 7.6 (5) Heatmap 5x9 -----------------------------------------------------
print("\n[5] Heatmap skenario x seed...")
fig, ax = plt.subplots(figsize=(11, 4.6))
sns.heatmap(M, annot=True, fmt=".4f", cmap="viridis",
            xticklabels=[str(s) for s in SEEDS], yticklabels=SKENARIO_ORDER,
            cbar_kws={"label": "Macro F1"}, ax=ax)
ax.set_xlabel("Seed"); ax.set_ylabel("Skenario")
ax.set_title("Macro F1 validasi: 5 skenario × 9 seed")
plt.tight_layout()
p = os.path.join(DIR_FIGS2, "heatmap_macro_f1_5x9.png")
plt.savefig(p, bbox_inches="tight"); plt.close()
gambar.append(p); print("   ", os.path.basename(p))

# --- 7.7 (6&7) Confusion matrix ---------------------------------------------
print("\n[6-7] Confusion matrix per skenario...")
cm_semua = {}
for sid in SKENARIO_ORDER:
    if sid not in data:
        continue
    yt, yp = [], []
    for sd in SEEDS:
        if sd in data[sid]:
            yt += data[sid][sd]["y_true_test"]
            yp += data[sid][sd]["y_pred_test"]
    if not yt:
        continue
    cm = confusion_matrix(yt, yp, labels=list(range(len(CLASSES))))
    cm_semua[sid] = cm

    # dinormalisasi (recall per kelas) — lebih mudah dibaca untuk kelas minoritas
    cmn = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=CLASSES, yticklabels=CLASSES,
                cbar_kws={"label": "jumlah"})
    axes[0].set_title(f"{sid} — confusion matrix (jumlah)")
    axes[0].set_xlabel("Prediksi"); axes[0].set_ylabel("Aktual")

    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", ax=axes[1],
                vmin=0, vmax=1, xticklabels=CLASSES, yticklabels=CLASSES,
                cbar_kws={"label": "proporsi"})
    axes[1].set_title(f"{sid} — dinormalisasi (recall per kelas)")
    axes[1].set_xlabel("Prediksi"); axes[1].set_ylabel("Aktual")

    plt.tight_layout()
    p = os.path.join(DIR_FIGS2, f"confusion_matrix_{sid}.png")
    plt.savefig(p, bbox_inches="tight"); plt.close()
    gambar.append(p); print(f"   confusion_matrix_{sid}.png")

# gabungan (rata-rata ternormalisasi)
if cm_semua:
    cmn_all = np.mean([cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
                       for cm in cm_semua.values()], axis=0)
    fig, ax = plt.subplots(figsize=(8, 6.4))
    sns.heatmap(cmn_all, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=CLASSES, yticklabels=CLASSES,
                cbar_kws={"label": "proporsi"}, ax=ax)
    ax.set_title("Confusion matrix ternormalisasi\n(rata-rata seluruh skenario)")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    plt.tight_layout()
    p = os.path.join(DIR_FIGS2, "confusion_matrix_gabungan.png")
    plt.savefig(p, bbox_inches="tight"); plt.close()
    gambar.append(p); print("   confusion_matrix_gabungan.png")

# --- 7.8 (8&9) F1 per kelas & recall minoritas ------------------------------
print("\n[8-9] F1 per kelas & recall kelas minoritas...")
f1_tab, rec_tab, prec_tab = {}, {}, {}
for sid in SKENARIO_ORDER:
    if sid not in data:
        continue
    yt, yp = [], []
    for sd in SEEDS:
        if sd in data[sid]:
            yt += data[sid][sd]["y_true_test"]
            yp += data[sid][sd]["y_pred_test"]
    if not yt:
        continue
    pr, rc, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=list(range(len(CLASSES))), zero_division=0)
    f1_tab[sid], rec_tab[sid], prec_tab[sid] = f1, rc, pr

if f1_tab:
    # F1 per kelas, dikelompokkan per skenario
    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = np.arange(len(CLASSES))
    w = 0.16
    for i, sid in enumerate(SKENARIO_ORDER):
        if sid in f1_tab:
            ax.bar(x + (i - 2) * w, f1_tab[sid], w, label=sid,
                   color=WARNA[sid], alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES)
    ax.set_ylabel("F1-score"); ax.set_xlabel("Kelas lesi")
    ax.set_title("F1-score per kelas pada test set (digabung 9 seed)")
    ax.legend(title="Skenario", ncol=5, fontsize=9)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    p = os.path.join(DIR_FIGS2, "per_kelas_f1.png")
    plt.savefig(p, bbox_inches="tight"); plt.close()
    gambar.append(p); print("   per_kelas_f1.png")

    # recall kelas minoritas
    minor = ["df", "vasc", "akiec", "bkl", "bcc", "mel"]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    x = np.arange(len(minor))
    for i, sid in enumerate(SKENARIO_ORDER):
        if sid in rec_tab:
            vals = [rec_tab[sid][CLASSES.index(c)] for c in minor]
            ax.plot(x, vals, marker="o", lw=2, ms=7, label=sid,
                    color=WARNA[sid])
    ax.set_xticks(x); ax.set_xticklabels(minor)
    ax.set_ylabel("Recall"); ax.set_xlabel("Kelas (urut dari paling minoritas)")
    ax.set_title("Recall per kelas — fokus kelas minoritas\n"
                 "(DF & VASC dilaporkan deskriptif sesuai proposal)")
    ax.legend(title="Skenario", ncol=5, fontsize=9)
    ax.set_ylim(-0.03, 1.05)
    ax.axvspan(-0.4, 1.4, color="orange", alpha=0.10, zorder=0)
    ax.text(0.5, 1.01, "kelas paling minoritas", ha="center", fontsize=8,
            color="darkorange")
    plt.tight_layout()
    p = os.path.join(DIR_FIGS2, "recall_kelas_minoritas.png")
    plt.savefig(p, bbox_inches="tight"); plt.close()
    gambar.append(p); print("   recall_kelas_minoritas.png")

# --- 7.9 (10) Durasi pelatihan ----------------------------------------------
print("\n[10] Durasi pelatihan...")
dur = {sid: [] for sid in SKENARIO_ORDER}
for sid in SKENARIO_ORDER:
    for sd in SEEDS:
        if sid in data and sd in data[sid]:
            dur[sid].append(data[sid][sd]["durasi_detik"] / 60.0)
if any(dur.values()):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    vals = [dur[s] if dur[s] else [0] for s in SKENARIO_ORDER]
    bp = boxplot_kompat(ax, vals, labels=SKENARIO_ORDER, patch_artist=True,
                        widths=0.6, medianprops=dict(color="black", lw=2))
    for patch, sid in zip(bp["boxes"], SKENARIO_ORDER):
        patch.set_facecolor(WARNA[sid]); patch.set_alpha(0.75)
    ax.set_ylabel("Durasi (menit)"); ax.set_xlabel("Skenario")
    ax.set_title("Durasi pelatihan per run\n(termasuk early stopping)")
    plt.tight_layout()
    p = os.path.join(DIR_FIGS2, "durasi_pelatihan.png")
    plt.savefig(p, bbox_inches="tight"); plt.close()
    gambar.append(p); print("   durasi_pelatihan.png")

# --- 7.10 (11) Ringkasan uji statistik --------------------------------------
print("\n[11] Ringkasan uji statistik...")
from scipy import stats as sps
if not np.any(np.isnan(M)):
    stat_f, p_f = sps.friedmanchisquare(*[M[k] for k in range(len(SKENARIO_ORDER))])
    hasil_uji = []
    for a, b in [("S2", "S1"), ("S3", "S1"), ("S4", "S1"), ("S5", "S1")]:
        ia, ib = SKENARIO_ORDER.index(a), SKENARIO_ORDER.index(b)
        st, pv = sps.wilcoxon(M[ia], M[ib], alternative="two-sided")
        hasil_uji.append((f"{a} vs {b}", pv))
    hasil_uji.sort(key=lambda z: z[1])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    # p-value vs ambang Holm
    ax = axes[0]
    nama = [h[0] for h in hasil_uji]
    pv = [h[1] for h in hasil_uji]
    amb = [0.05 / (len(hasil_uji) - i) for i in range(len(hasil_uji))]
    x = np.arange(len(nama)); w = 0.36
    ax.bar(x - w / 2, pv, w, label="p-value", color="#4C72B0")
    ax.bar(x + w / 2, amb, w, label="ambang Holm", color="#C44E52", alpha=0.8)
    for i, (p_, a_) in enumerate(zip(pv, amb)):
        ax.text(i - w / 2, p_ + 0.002, f"{p_:.4f}", ha="center", fontsize=8)
        ax.text(i + w / 2, a_ + 0.002, f"{a_:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(nama, rotation=12)
    ax.set_ylabel("Nilai p"); ax.legend(fontsize=9)
    ax.set_title("Uji Wilcoxon berpasangan vs ambang Holm bertahap")

    # peringkat rata-rata per skenario
    ax = axes[1]
    ranks = np.array([sps.rankdata(-M[:, j]) for j in range(M.shape[1])]).mean(axis=0)
    ax.bar(SKENARIO_ORDER, ranks, color=[WARNA[s] for s in SKENARIO_ORDER], alpha=0.85)
    for i, r in enumerate(ranks):
        ax.text(i, r + 0.06, f"{r:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("Peringkat rata-rata (1 = terbaik)")
    ax.invert_yaxis()
    ax.set_title(f"Peringkat rata-rata antar skenario\n"
                 f"Friedman: chi2={stat_f:.3f}, p={p_f:.6f}")
    plt.tight_layout()
    p = os.path.join(DIR_FIGS2, "ringkasan_uji_statistik.png")
    plt.savefig(p, bbox_inches="tight"); plt.close()
    gambar.append(p); print("   ringkasan_uji_statistik.png")

# --- 7.11 (12) Tabel mentah CSV ---------------------------------------------
print("\n[12] Tabel mentah untuk Bab IV...")
rows = []
for sid in SKENARIO_ORDER:
    for sd in SEEDS:
        if sid in data and sd in data[sid]:
            h = data[sid][sd]
            rows.append({
                "skenario": sid, "seed": sd,
                "val_macro_f1": h["val_macro_f1_terbaik"],
                "val_accuracy": h["val_accuracy_terbaik"],
                "epoch": h["epoch_dijalankan"],
                "durasi_menit": round(h["durasi_detik"] / 60, 1),
            })
df = pd.DataFrame(rows)
p_csv = os.path.join(DIR_FIGS2, "tabel_hasil.csv")
df.to_csv(p_csv, index=False)
print("   tabel_hasil.csv")

# tabel agregat (langsung untuk Tabel 3.12)
agg = df.groupby("skenario")["val_macro_f1"].agg(["count", "mean", "std", "min", "max"])
p_agg = os.path.join(DIR_FIGS2, "tabel_3_12_agregat.csv")
agg.to_csv(p_agg)
print("   tabel_3_12_agregat.csv")
print()
print(agg.round(4))

# --- 7.12 Rangkuman ---------------------------------------------------------
print("\n" + "=" * 76)
print(f"SELESAI — {len(gambar)} gambar dibuat di {DIR_FIGS2}")
print("=" * 76)
for g in gambar:
    print("  ", os.path.basename(g))
print(f"\nTabel CSV: tabel_hasil.csv, tabel_3_12_agregat.csv")
print("\nGambar-gambar ini siap dipakai di Bab IV:")
print("  - Tabel 3.12      <- tabel_3_12_agregat.csv")
print("  - Grafik pelatihan<- kurva_pelatihan_S1..S5.png")
print("  - Perbandingan    <- bar_mean_sd_macro_f1.png, boxplot_...png")
print("  - Confusion matrix<- confusion_matrix_S1..S5.png")
print("  - Kelas minoritas <- recall_kelas_minoritas.png, per_kelas_f1.png")
print("  - Uji statistik   <- ringkasan_uji_statistik.png")
