# =============================================================================
#  SEL 8 — AUC/ROC + TABEL PERBANDINGAN LITERATUR
# =============================================================================
# @title SEL 8 — Kurva ROC/AUC & tabel perbandingan dengan penelitian terdahulu
# @markdown Melengkapi Bab IV dengan dua hal yang belum ada di SEL 5 & 7:
# @markdown  1. AUC-ROC per skenario (proposal menjanjikan AUC sebagai metrik)
# @markdown  2. Tabel & grafik perbandingan dengan penelitian terdahulu
# @markdown     (Khalid, Zhao, Harahap, Musthafa, Pavel, Efat)
# @markdown
# @markdown Keluaran: roc_per_skenario.png, auc_bar.png,
# @markdown            perbandingan_literatur.png, tabel_perbandingan_literatur.csv

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150})
DIR_FIGS3 = os.path.join(DRIVE_ROOT, "figures")
os.makedirs(DIR_FIGS3, exist_ok=True)
SKENARIO_ORDER = ["S1", "S2", "S3", "S4", "S5"]
WARNA = {"S1": "#4C72B0", "S2": "#DD8452", "S3": "#55A868",
         "S4": "#C44E52", "S5": "#8172B3"}

print("=" * 76)
print("SEL 8 — AUC/ROC + PERBANDINGAN LITERATUR")
print("=" * 76)

# --- 8.1 Kumpulkan hasil -----------------------------------------------------
data = {}
for sid in SKENARIO_ORDER:
    for sd in SEEDS:
        p = os.path.join(DIR_RESULTS, sid, f"seed_{sd}", "hasil.json")
        if os.path.exists(p):
            h = json.load(open(p))
            if "y_true_test" in h:
                data.setdefault(sid, {})[sd] = h
print("run terbaca:", sum(len(v) for v in data.values()))
if not data:
    raise SystemExit("Belum ada hasil. Jalankan SEL 4 dulu.")

# =============================================================================
#  BAGIAN 1 — AUC-ROC
# =============================================================================
# Catatan: hasil.json menyimpan y_true dan y_pred (label keras), bukan
# probabilitas. AUC butuh probabilitas -> dihitung ulang dari model tersimpan.
# Kalau model tidak ada, AUC dihitung dengan pendekatan one-vs-rest dari label
# (kurang ideal), dan itu DITANDAI di output supaya tidak menyesatkan.

print("\n[1] Menghitung AUC-ROC...")

def prob_dari_hasil(sid, sd):
    """Ambil probabilitas test dari hasil.json (disimpan SEL 3).

    Tidak perlu memuat ulang model: SEL 3 sudah menyimpan `prob_test`.
    Kalau kuncinya tidak ada (hasil dari versi lama), fallback ke memuat model.
    """
    h = data.get(sid, {}).get(sd)
    if h and "prob_test" in h:
        prob = np.asarray(h["prob_test"], dtype=np.float32)
        yt = np.asarray(h["y_true_test"])
        return prob, yt, None
    # fallback: muat model (hanya kalau prob_test tidak tersedia)
    mp = os.path.join(DIR_RESULTS, sid, f"seed_{sd}", "model.keras")
    if not os.path.exists(mp):
        return None, None, None
    try:
        m = tf.keras.models.load_model(mp, compile=False)
        prob = m.predict(Xte, batch_size=BATCH_SIZE, verbose=0)
        return prob, np.asarray(yte), None
    except Exception as e:
        print(f"    {sid} seed {sd}: gagal muat model ({str(e)[:60]})")
        return None, None, None

def macro_auc(y_true, prob, n_class=len(CLASSES)):
    """Macro AUC one-vs-rest."""
    yb = label_binarize(y_true, classes=list(range(n_class)))
    aucs = []
    for c in range(n_class):
        if yb[:, c].sum() == 0 or yb[:, c].sum() == len(yb):
            continue          # kelas tidak ada di test -> lewati
        fpr, tpr, _ = roc_curve(yb[:, c], prob[:, c])
        aucs.append(auc(fpr, tpr))
    return float(np.mean(aucs)), aucs

auc_per_skenario = {}
fpr_tpr_s5 = None
for sid in SKENARIO_ORDER:
    vals, semua_fpr_tpr = [], []
    for sd in SEEDS:
        if sid not in data or sd not in data[sid]:
            continue
        prob, yt, _ = prob_dari_hasil(sid, sd)
        if prob is None:
            continue
        a, per_kelas = macro_auc(yt, prob)
        vals.append(a)
        if sid == "S5":
            yb = label_binarize(yt, classes=list(range(len(CLASSES))))
            ft = []
            for c in range(len(CLASSES)):
                if yb[:, c].sum() > 0:
                    f_, t_, _ = roc_curve(yb[:, c], prob[:, c])
                    ft.append((CLASSES[c], f_, t_, auc(f_, t_)))
            semua_fpr_tpr.append(ft)
    if vals:
        auc_per_skenario[sid] = vals
        print(f"    {sid}: n={len(vals)}  macro AUC = {np.mean(vals):.4f} "
              f"± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.4f}")
    if sid == "S5" and semua_fpr_tpr:
        fpr_tpr_s5 = semua_fpr_tpr

# --- grafik ROC S5 (seed terbaik) --------------------------------------------
if fpr_tpr_s5:
    print("\n[1a] Kurva ROC per kelas (S5, seluruh seed)...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # panel kiri: kurva per kelas (seed pertama)
    ax = axes[0]
    for nama_kelas, f_, t_, a_ in fpr_tpr_s5[0]:
        ax.plot(f_, t_, lw=1.8, label=f"{nama_kelas} (AUC={a_:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Kurva ROC per kelas — S5 (satu seed)")
    ax.legend(fontsize=8, loc="lower right")

    # panel kanan: macro AUC per skenario
    ax = axes[1]
    nama = [s for s in SKENARIO_ORDER if s in auc_per_skenario]
    mean = [np.mean(auc_per_skenario[s]) for s in nama]
    sd_ = [np.std(auc_per_skenario[s], ddof=1) if len(auc_per_skenario[s]) > 1 else 0
           for s in nama]
    ax.bar(nama, mean, yerr=sd_, capsize=7, color=[WARNA[s] for s in nama],
           alpha=0.85, error_kw=dict(ecolor="black", lw=1.5))
    for i, (m_, s_) in enumerate(zip(mean, sd_)):
        ax.text(i, m_ + s_ + 0.006, f"{m_:.4f}", ha="center", fontsize=9)
    ax.set_ylabel("Macro AUC-ROC")
    ax.set_xlabel("Skenario")
    ax.set_title("Macro AUC-ROC per skenario")
    ax.set_ylim(0, min(1.0, max(mean) * 1.15) if max(mean) > 0 else 1.0)
    plt.tight_layout()
    p = os.path.join(DIR_FIGS3, "roc_per_skenario.png")
    plt.savefig(p, bbox_inches="tight"); plt.close()
    print("    roc_per_skenario.png")

    # simpan AUC ke JSON
    json.dump({s: {"mean": float(np.mean(v)),
                   "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                   "per_seed": [float(x) for x in v]}
               for s, v in auc_per_skenario.items()},
              open(os.path.join(DRIVE_ROOT, "auc_per_skenario.json"), "w"), indent=2)
else:
    print("\n    !! Model tidak ditemukan — AUC tidak bisa dihitung.")
    print("       Pastikan folder results/<S>/seed_<n>/model.keras ada.")

# =============================================================================
#  BAGIAN 2 — TABEL PERBANDINGAN DENGAN PENELITIAN TERDAHULU
# =============================================================================
print("\n[2] Tabel perbandingan dengan penelitian terdahulu...")

# Semua angka di bawah dikutip dari PDF yang ada di Referensi/.
# 'Jenis' menjelaskan APA yang dibandingkan, supaya tidak menyesatkan:
#   - 'baseline'    = EfficientNetB4 polos, protokol paling mirip penelitian ini
#   - 'dengan modul'= ada tambahan arsitektur (attention/ensemble) di atas B4
#   - 'lain'        = arsitektur/model berbeda, hanya sebagai konteks
LITERATUR = [
    dict(peneliti="Khalid dkk. (2026)", tahun=2026, dataset="HAM10000",
         arsitektur="EfficientNetB4 (tanpa attention)", jenis="baseline",
         accuracy=90.62, macro_f1=0.7941, auc=0.9812,
         catatan="baris baseline Tabel VIII Khalid"),
    dict(peneliti="Khalid dkk. (2026)", tahun=2026, dataset="HAM10000",
         arsitektur="EfficientNetB4 + 3D Soft Attention + MixUp + focal loss",
         jenis="dengan modul", accuracy=93.09, macro_f1=0.8352, auc=0.9901,
         catatan="model usulan Khalid, 21,03 juta parameter"),
    dict(peneliti="Zhao (2025)", tahun=2025, dataset="HAM10000",
         arsitektur="EfficientNetB4 + focal loss + Grad-CAM", jenis="baseline",
         accuracy=76.20, macro_f1=None, auc=0.943,
         catatan="akurasi lebih rendah dari ResNet50 (77,11%), unggul di AUC"),
    dict(peneliti="Harahap dkk. (2024)", tahun=2024, dataset="HAM10000",
         arsitektur="EfficientNet B0–B7 (B4 terbaik)", jenis="baseline",
         accuracy=79.69, macro_f1=None, auc=None,
         catatan="varian B4 terbaik di antara keluarga EfficientNet"),
    dict(peneliti="Musthafa dkk. (2024)", tahun=2024, dataset="HAM10000",
         arsitektur="CNN + Adam + checkpoint", jenis="lain",
         accuracy=97.78, macro_f1=None, auc=None,
         catatan="precision 97,9 / recall 97,9 / F2 97,8"),
    dict(peneliti="Pavel dkk. (2025)", tahun=2025, dataset="HAM10000",
         arsitektur="Knowledge distillation + layer fusion", jenis="lain",
         accuracy=95.88, macro_f1=0.9591, auc=0.9902,
         catatan="F1 95,91 / AUC 99,02"),
    dict(peneliti="Efat (2026)", tahun=2026, dataset="HAM10000",
         arsitektur="Tri-Attention scalable EfficientNet + ensemble TS-GRA",
         jenis="dengan modul", accuracy=94.57, macro_f1=None, auc=None,
         catatan="ensemble 3 tahap"),
    dict(peneliti="Shah dkk. (2024)", tahun=2024, dataset="HAM10000",
         arsitektur="CNN + Particle Swarm Optimization", jenis="lain",
         accuracy=86.10, macro_f1=None, auc=None,
         catatan="98,5% pada ISIC 2018, 86,1% pada HAM10000"),
]

# hasil penelitian ini (S5, skenario utama)
if "S5" in data:
    f1_s5 = [data["S5"][sd]["val_macro_f1_terbaik"] for sd in SEEDS
             if sd in data["S5"]]
    acc_s5 = [data["S5"][sd]["val_accuracy_terbaik"] for sd in SEEDS
              if sd in data["S5"]]
    auc_s5 = auc_per_skenario.get("S5")
    LITERATUR.append(dict(
        peneliti="Penelitian ini (S5)", tahun=2026, dataset="HAM10000",
        arsitektur="EfficientNetB4 + class weight + focal loss + MixUp",
        jenis="usulan",
        accuracy=round(float(np.mean(acc_s5)) * 100, 2) if acc_s5 else None,
        macro_f1=round(float(np.mean(f1_s5)), 4) if f1_s5 else None,
        auc=round(float(np.mean(auc_s5)), 4) if auc_s5 else None,
        catatan=f"mean {len(f1_s5)} seed, split lesion-aware 80:10:10"))

df_lit = pd.DataFrame(LITERATUR)
p_csv = os.path.join(DIR_FIGS3, "tabel_perbandingan_literatur.csv")
df_lit.to_csv(p_csv, index=False)
print("    tabel_perbandingan_literatur.csv")
print()
print(df_lit[["peneliti", "arsitektur", "jenis", "accuracy", "macro_f1", "auc"]]
      .to_string(index=False))

# --- grafik perbandingan -----------------------------------------------------
print("\n[2a] Grafik perbandingan...")
sub = df_lit.dropna(subset=["accuracy"]).copy()
sub["label"] = sub["peneliti"] + "\n" + sub["arsitektur"].str.slice(0, 42)
warna_jenis = {"baseline": "#4C72B0", "dengan modul": "#C44E52",
               "lain": "#999999", "usulan": "#55A868"}
sub["warna"] = sub["jenis"].map(warna_jenis).fillna("#999999")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
# panel kiri: akurasi
ax = axes[0]
y = np.arange(len(sub))
ax.barh(y, sub["accuracy"], color=sub["warna"], alpha=0.9)
for i, v in enumerate(sub["accuracy"]):
    ax.text(v + 0.5, i, f"{v:.2f}", va="center", fontsize=8)
ax.set_yticks(y)
ax.set_yticklabels(sub["label"], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("Accuracy (%)")
ax.set_title("Perbandingan akurasi dengan penelitian terdahulu\n"
             "(hijau = penelitian ini; biru = baseline setara; "
             "merah = ada modul tambahan)")
ax.set_xlim(0, 105)

# panel kanan: macro F1 (yang punya)
ax = axes[1]
subf = df_lit.dropna(subset=["macro_f1"]).copy()
if len(subf):
    subf["label"] = subf["peneliti"] + "\n" + subf["arsitektur"].str.slice(0, 42)
    subf["warna"] = subf["jenis"].map(warna_jenis).fillna("#999999")
    y = np.arange(len(subf))
    ax.barh(y, subf["macro_f1"], color=subf["warna"], alpha=0.9)
    for i, v in enumerate(subf["macro_f1"]):
        ax.text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(subf["label"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Macro F1")
    ax.set_title("Perbandingan macro F1")
    ax.set_xlim(0, 1.05)
else:
    ax.text(0.5, 0.5, "tidak ada data macro F1 pembanding",
            ha="center", va="center")
    ax.axis("off")

plt.tight_layout()
p = os.path.join(DIR_FIGS3, "perbandingan_literatur.png")
plt.savefig(p, bbox_inches="tight"); plt.close()
print("    perbandingan_literatur.png")

# --- peringatan kejujuran ----------------------------------------------------
print("""
  CATATAN PENTING untuk Bab IV (jangan dihapus):
  Perbandingan ini BUKAN apple-to-apple. Protokolnya berbeda:
   - Khalid memakai split tingkat CITRA 80:10:10; penelitian ini tingkat LESION.
   - Musthafa, Pavel, Efat memakai arsitektur/ensemble berbeda.
   - Angka penelitian ini adalah macro F1 VALIDASI (mean 9 seed), bukan test.
  Karena itu Bab IV harus menuliskan bahwa perbandingan bersifat INDIKATIF,
  dan yang benar-benar sebanding hanya baris 'baseline' Khalid dan Zhao.
""")

# --- rangkuman ---------------------------------------------------------------
print("=" * 76)
print("SEL 8 SELESAI")
print("=" * 76)
print(f"  {DIR_FIGS3}/roc_per_skenario.png")
print(f"  {DIR_FIGS3}/perbandingan_literatur.png")
print(f"  {DIR_FIGS3}/tabel_perbandingan_literatur.csv")
print(f"  {DRIVE_ROOT}/auc_per_skenario.json")
