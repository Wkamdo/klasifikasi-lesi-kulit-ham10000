"""SEL 10 — Metrik standar literatur untuk SEMUA run (tanpa sklearn, tanpa retraining).

Kenapa ada: pembanding (Khalid 2026, Aymen 2025, Shah 2024) melaporkan lebih dari
accuracy + macro F1. Sel ini menghitung ulang dari hasil.json yang sudah ada
(y_true_test, y_pred_test, prob_test) sehingga metrik penelitian ini sebanding
dengan tabel mereka — tanpa satu pun run ulang.

Keluaran:
  metrik_literatur_per_run.csv   satu baris per run
  metrik_literatur_agregat.csv   rata-rata ± SD per skenario
  (dicetak) tabel per kelas skenario utama + analisis pasangan salah klasifikasi

Pemakaian di Kaggle/Colab:
  ROOT = direktori yang memuat results/S*/seed_*/hasil.json
  python sel10_metrik_literatur.py [ROOT]
"""

import glob
import json
import math
import os
import statistics as st
import sys

CLS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
K = len(CLS)
ROOT = sys.argv[1] if len(sys.argv) > 1 else "hasil_skripsi"


def hitung_metrik(y_true, y_pred, prob=None):
    cm = [[0] * K for _ in range(K)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    n = sum(sum(r) for r in cm)

    prec, rec, spec, f1s, sup = [], [], [], [], []
    for c in range(K):
        tp = cm[c][c]
        fn = sum(cm[c]) - tp
        fp = sum(cm[r][c] for r in range(K)) - tp
        tn = n - tp - fn - fp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        s = tn / (tn + fp) if (tn + fp) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        prec.append(p); rec.append(r); spec.append(s); f1s.append(f); sup.append(sum(cm[c]))

    acc = sum(cm[c][c] for c in range(K)) / n
    rowsum = [sum(cm[c]) for c in range(K)]
    colsum = [sum(cm[r][c] for r in range(K)) for c in range(K)]
    t_sum = sum(a * b for a, b in zip(rowsum, colsum))

    den = math.sqrt((n * n - sum(v * v for v in rowsum)) * (n * n - sum(v * v for v in colsum)))
    mcc = (sum(cm[c][c] for c in range(K)) * n - t_sum) / den if den else 0.0
    pe = t_sum / (n * n)
    kappa = (acc - pe) / (1 - pe) if pe != 1 else 0.0

    top2 = None
    if prob:
        top2 = sum(1 for t, z in zip(y_true, prob)
                   if t in sorted(range(K), key=lambda i: -z[i])[:2]) / n

    return {
        "accuracy": acc,
        "macro_precision": st.mean(prec),
        "macro_recall": st.mean(rec),
        "macro_f1": st.mean(f1s),
        "macro_specificity": st.mean(spec),
        "weighted_precision": sum(p * w for p, w in zip(prec, sup)) / n,
        "weighted_recall": sum(r * w for r, w in zip(rec, sup)) / n,
        "weighted_f1": sum(f * w for f, w in zip(f1s, sup)) / n,
        "mcc": mcc,
        "cohen_kappa": kappa,
        "top2_accuracy": top2,
        "_per_class": {CLS[c]: dict(precision=prec[c], recall=rec[c], specificity=spec[c],
                                    f1=f1s[c], support=sup[c]) for c in range(K)},
        "_cm": cm,
    }


def muat(root):
    hasil = []
    for p in sorted(glob.glob(os.path.join(root, "results", "S*", "seed_*", "hasil.json"))):
        with open(p) as f:
            d = json.load(f)
        hasil.append(d)
    return hasil


def tulis_csv(path, baris, kolom):
    with open(path, "w", newline="") as f:
        f.write(",".join(kolom) + "\n")
        for r in baris:
            f.write(",".join(str(r[k]) for k in kolom) + "\n")


def main():
    data = muat(ROOT)
    if not data:
        print("Tidak ada hasil.json di", os.path.join(ROOT, "results"))
        return 1
    print("run terbaca:", len(data))

    per_run = []
    for d in data:
        m = hitung_metrik(d["y_true_test"], d["y_pred_test"], d.get("prob_test"))
        m["skenario"] = d["skenario"]
        m["seed"] = d["seed"]
        per_run.append(m)

    kolom = ["skenario", "seed", "accuracy", "macro_precision", "macro_recall", "macro_f1",
             "macro_specificity", "weighted_precision", "weighted_recall", "weighted_f1",
             "mcc", "cohen_kappa", "top2_accuracy"]
    out1 = os.path.join(ROOT, "metrik_literatur_per_run.csv")
    tulis_csv(out1, per_run, kolom)

    agregat = []
    for s in ("S1", "S2", "S3", "S4", "S5"):
        rs = [r for r in per_run if r["skenario"] == s]
        if not rs:
            continue
        a = {"skenario": s, "n_seed": len(rs)}
        for k in kolom[2:]:
            v = [r[k] for r in rs if r[k] is not None]
            a[k] = "%.4f;%.4f" % (st.mean(v), st.stdev(v)) if len(v) > 1 else "%.4f;0" % st.mean(v)
        agregat.append(a)
    out2 = os.path.join(ROOT, "metrik_literatur_agregat.csv")
    tulis_csv(out2, agregat, ["skenario", "n_seed"] + kolom[2:])

    print("\n%-4s %-6s %-17s %-17s %-17s %-17s" %
          ("S", "n", "accuracy", "macro_F1", "macro_specificity", "MCC"))
    for a in agregat:
        def f(k):
            m, sd = a[k].split(";")
            return "%s±%s" % (m, sd)
        print("%-4s %-6d %-17s %-17s %-17s %-17s" %
              (a["skenario"], a["n_seed"], f("accuracy"), f("macro_f1"),
               f("macro_specificity"), f("mcc")))

    for s in ("S5", "S1"):
        rs = [r for r in per_run if r["skenario"] == s]
        if not rs:
            continue
        print("\nPER KELAS %s (rata-rata %d seed)" % (s, len(rs)))
        print("%-7s %8s %8s %8s %8s" % ("kelas", "prec", "recall", "spec", "f1"))
        for c in CLS:
            vals = {k: st.mean(r["_per_class"][c][k] for r in rs)
                    for k in ("precision", "recall", "specificity", "f1")}
            print("%-7s %8.4f %8.4f %8.4f %8.4f" %
                  (c, vals["precision"], vals["recall"], vals["specificity"], vals["f1"]))

        tot = {}
        for r in rs:
            cm = r["_cm"]
            for i in range(K):
                for j in range(K):
                    if i != j and cm[i][j]:
                        tot[(CLS[i], CLS[j])] = tot.get((CLS[i], CLS[j]), 0) + cm[i][j]
        semua = sum(tot.values())
        print("total salah klasifikasi:", semua)
        print("5 pasangan terbanyak:")
        for (a, b), v in sorted(tot.items(), key=lambda x: -x[1])[:5]:
            print("   %s -> %s : %d (%.1f%% dari semua kesalahan)" % (a, b, v, 100 * v / semua))

    print("\nsimpan:", out1)
    print("simpan:", out2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
