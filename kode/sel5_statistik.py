# =============================================================================
#  SEL 5 — ANALISIS STATISTIK + TABEL BAB IV
# =============================================================================
# @title SEL 5 — Uji Friedman, Wilcoxon, Holm + tabel hasil
# @markdown Membaca semua hasil.json dari 45 run, lalu:
# @markdown 1) Tabel mean +- SD per skenario (untuk Tabel 3.12)
# @markdown 2) Uji Friedman (omnibus, k=5)
# @markdown 3) Uji Wilcoxon berpasangan S2-S5 vs S1 + koreksi Holm (4 uji)
# @markdown 4) Confusion matrix + per-kelas F1 untuk model terbaik

import os
import json
import glob
import numpy as np
from scipy import stats
from sklearn.metrics import (confusion_matrix, classification_report,
                             precision_recall_fscore_support)

SKENARIO_ORDER = ["S1", "S2", "S3", "S4", "S5"]

# --- 5.1 Kumpulkan hasil -----------------------------------------------------
data = {}
for sid in SKENARIO_ORDER:
    for sd in SEEDS:
        p = os.path.join(DIR_RESULTS, sid, f"seed_{sd}", "hasil.json")
        if os.path.exists(p):
            h = json.load(open(p))
            if "val_macro_f1_terbaik" in h:
                data.setdefault(sid, {})[sd] = h

print("=" * 78)
print("KELENGKAPAN DATA")
print("=" * 78)
for sid in SKENARIO_ORDER:
    n = len(data.get(sid, {}))
    print(f"  {sid}: {n}/{len(SEEDS)} seed")
cukup = all(len(data.get(s, {})) == len(SEEDS) for s in SKENARIO_ORDER)
if not cukup:
    print("\n!! Belum lengkap. Jalankan SEL 4 dulu sampai semua 45 run selesai.")
    raise SystemExit("Data belum lengkap.")

# matriks 5 skenario x 9 seed (blok seed = pasangan untuk Friedman/Wilcoxon)
M = np.array([[data[s][sd]["val_macro_f1_terbaik"] for sd in SEEDS]
              for s in SKENARIO_ORDER])
print("\nMatriks macro F1 (baris=skenario, kolom=seed):")
print(M.round(4))

# --- 5.2 Tabel mean +- SD ----------------------------------------------------
print("\n" + "=" * 78)
print("TABEL 3.12 — Rata-rata +- Simpangan Baku Macro F1 (5 skenario x 9 seed)")
print("=" * 78)
print(f"{'Skenario':10s} {'Nama':44s} {'Mean':>8s} {'SD':>8s} {'Min':>8s} {'Max':>8s}")
print("-" * 78)
for k, sid in enumerate(SKENARIO_ORDER):
    row = M[k]
    print(f"{sid:10s} {SCENARIOS[sid]['nama'][:44]:44s} "
          f"{row.mean():8.4f} {row.std(ddof=1):8.4f} {row.min():8.4f} {row.max():8.4f}")

# --- 5.3 Uji Friedman (omnibus) ---------------------------------------------
print("\n" + "=" * 78)
print("UJI FRIEDMAN (omnibus, k=5 skenario, blok = 9 seed)")
print("=" * 78)
stat_f, p_f = stats.friedmanchisquare(*[M[k] for k in range(len(SKENARIO_ORDER))])
print(f"  statistik chi2 = {stat_f:.4f}")
print(f"  p-value        = {p_f:.6f}")
print(f"  keputusan      = {'TOLAK H0 (ada perbedaan signifikan antar skenario)' if p_f < 0.05 else 'GAGAL TOLAK H0 (tidak ada bukti perbedaan)'}")

# --- 5.4 Wilcoxon berpasangan + Holm (4 perbandingan vs S1) -----------------
print("\n" + "=" * 78)
print("UJI WILCOXON BERPASANGAN + KOREKSI HOLM (S2,S3,S4,S5 masing-masing vs S1)")
print("=" * 78)
print("  Catatan: Holm adalah prosedur BERTAHAP. Ambangnya berurutan, bukan satu nilai.")
print()

pasangan = [("S2", "S1"), ("S3", "S1"), ("S4", "S1"), ("S5", "S1")]
hasil_uji = []
for a, b in pasangan:
    ia, ib = SKENARIO_ORDER.index(a), SKENARIO_ORDER.index(b)
    try:
        st, pv = stats.wilcoxon(M[ia], M[ib], alternative="two-sided")
    except ValueError as e:
        st, pv = np.nan, 1.0
        print(f"  {a} vs {b}: uji tidak bisa dijalankan ({e})")
    hasil_uji.append({"pasangan": f"{a} vs {b}", "stat": float(st), "p": float(pv)})

# urutkan p menaik untuk prosedur Holm
hasil_uji.sort(key=lambda x: x["p"])
m_uji = len(hasil_uji)
alpha = 0.05
print(f"  {'Perbandingan':14s} {'p-value':>10s} {'ambang Holm':>12s} {'keputusan':>10s}")
print("-" * 78)
berhenti = False
for k, h in enumerate(hasil_uji):
    ambang = alpha / (m_uji - k)
    if berhenti:
        putus = "berhenti"
    elif h["p"] <= ambang:
        putus = "SIGNIFIKAN"
    else:
        putus = "tidak sig."
        berhenti = True
    print(f"  {h['pasangan']:14s} {h['p']:10.6f} {ambang:12.4f} {putus:>10s}")
    h["ambang_holm"] = ambang
    h["keputusan"] = putus

print(f"\n  Urutan ambang Holm untuk 4 uji: "
      f"{[round(alpha/(m_uji-k), 4) for k in range(m_uji)]}")

# --- 5.5 Per-kelas & confusion matrix model terbaik -------------------------
print("\n" + "=" * 78)
print("PER-KELAS (S5 = skenario utama) — digabung lintas 9 seed")
print("=" * 78)
yt_all, yp_all = [], []
for sd in SEEDS:
    h = data["S5"][sd]
    yt_all += h["y_true_test"]
    yp_all += h["y_pred_test"]
yt_all = np.array(yt_all)
yp_all = np.array(yp_all)

print(f"  total prediksi test (9 seed): {len(yt_all)} "
      f"(= {len(yt_all)//9} citra x 9 seed)")
print()
print(classification_report(yt_all, yp_all, target_names=CLASSES,
                            digits=4, zero_division=0))

print("Confusion matrix (baris=aktual, kolom=prediksi):")
cm = confusion_matrix(yt_all, yp_all, labels=list(range(len(CLASSES))))
print(f"  {'':8s}" + "".join(f"{c:>8s}" for c in CLASSES))
for i, c in enumerate(CLASSES):
    print(f"  {c:8s}" + "".join(f"{v:8d}" for v in cm[i]))

# recall kelas minoritas (proposal: DF & VASC dilaporkan deskriptif)
print("\nRecall kelas minoritas (deskriptif, bukan inferensi formal — sesuai proposal):")
prec, rec, f1, sup = precision_recall_fscore_support(
    yt_all, yp_all, labels=list(range(len(CLASSES))), zero_division=0)
for c in ["df", "vasc"]:
    k = CLASSES.index(c)
    print(f"  {c:6s} n={sup[k]:5d}  precision={prec[k]:.4f}  "
          f"recall={rec[k]:.4f}  f1={f1[k]:.4f}")
print("  Catatan: DF dan VASC berjumlah sangat sedikit di test set (proposal: 9 dan 16 citra),")
print("           sehingga nilainya ditafsirkan secara deskriptif.")

# --- 5.6 Simpan ringkasan ----------------------------------------------------
out = {
    "matriks_macro_f1": {sid: M[k].tolist() for k, sid in enumerate(SKENARIO_ORDER)},
    "tabel_312": {sid: {"mean": float(M[k].mean()), "sd": float(M[k].std(ddof=1)),
                        "min": float(M[k].min()), "max": float(M[k].max())}
                  for k, sid in enumerate(SKENARIO_ORDER)},
    "friedman": {"chi2": float(stat_f), "p": float(p_f)},
    "wilcoxon_holm": hasil_uji,
    "per_kelas_s5": {CLASSES[k]: {"precision": float(prec[k]),
                                  "recall": float(rec[k]), "f1": float(f1[k]),
                                  "support": int(sup[k])}
                     for k in range(len(CLASSES))},
    "confusion_matrix_s5": cm.tolist(),
    "classes": CLASSES,
}
p_out = os.path.join(DRIVE_ROOT, "hasil_statistik.json")
json.dump(out, open(p_out, "w"), indent=2)
print(f"\nHasil lengkap disimpan ke: {p_out}")
print("SEL 5 SELESAI — data siap ditulis ke Bab IV.")
