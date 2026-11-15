"""SEL 11 — Metrik KHALID-SET SAJA (untuk naskah), tanpa metrik tambahan.

Dasar: Khalid dkk. (2026), ETASR 16(2):33525-33530.
Kalimat sumbernya: "Performance was assessed using accuracy, precision, recall,
macro F1-score, and ROC-AUC on the held-out test set (n = 1.002)" ditambah
per-class precision/recall/F1 (Table V), 5-fold stratified CV mean ± std,
confusion matrix + analisis pasangan salah klasifikasi, uji signifikansi
(p < 0.05, Table VI), dan efisiensi (21,03 juta parameter, 42 FPS).

Yang SENGAJA TIDAK dihitung di sini (ada di arsip, tidak dipakai di naskah):
weighted F1, specificity, MCC, Cohen kappa, top-2 accuracy.

Keluaran (di ROOT):
  metrik_khalid_per_run.csv     akurasi/precision/recall/macro F1/AUC per run
  metrik_khalid_agregat.csv     rata-rata ± SD per skenario
  metrik_khalid_per_kelas.csv   precision, recall, F1 per kelas per skenario
  metrik_khalid_pasangan.csv    pasangan salah klasifikasi + persentase

Pemakaian: python sel11_metrik_khalid.py [ROOT]
"""

import glob
import json
import os
import statistics as st
import sys

CLS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
K = len(CLS)
ROOT = sys.argv[1] if len(sys.argv) > 1 else "hasil_skripsi"
SKENARIO = ("S1", "S2", "S3", "S4", "S5")


def auc_ovr(prob, y_true, kelas):
    """AUC one-vs-rest kelas `kelas` (Mann-Whitney, tie = rank rata-rata)."""
    skor = [(p[kelas], 1 if t == kelas else 0) for p, t in zip(prob, y_true)]
    skor.sort(key=lambda x: x[0])
    n = len(skor)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and skor[j + 1][0] == skor[i][0]:
            j += 1
        rata = (i + j) / 2.0 + 1.0          # rank 1-based, rata untuk nilai kembar
        for t in range(i, j + 1):
            ranks[t] = rata
        i = j + 1
    n_pos = sum(s for _, s in skor)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    jumlah_rank_pos = sum(r for r, (_, s) in zip(ranks, skor) if s == 1)
    return (jumlah_rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def hitung(y_true, y_pred, prob):
    cm = [[0] * K for _ in range(K)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    n = sum(sum(r) for r in cm)

    per_kelas = {}
    for c in range(K):
        tp = cm[c][c]
        fn = sum(cm[c]) - tp
        fp = sum(cm[r][c] for r in range(K)) - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_kelas[CLS[c]] = dict(precision=prec, recall=rec, f1=f1, support=sum(cm[c]))

    aucs = [auc_ovr(prob, y_true, c) for c in range(K)] if prob else []
    auc_makro = st.mean([a for a in aucs if a is not None]) if aucs else None

    pasangan = {}
    for i in range(K):
        for j in range(K):
            if i != j and cm[i][j]:
                pasangan["%s>%s" % (CLS[i], CLS[j])] = pasangan.get("%s>%s" % (CLS[i], CLS[j]), 0) + cm[i][j]

    return {
        "accuracy": sum(cm[c][c] for c in range(K)) / n,
        "precision": st.mean(v["precision"] for v in per_kelas.values()),
        "recall": st.mean(v["recall"] for v in per_kelas.values()),
        "macro_f1": st.mean(v["f1"] for v in per_kelas.values()),
        "roc_auc_macro": auc_makro,
        "_per_kelas": per_kelas,
        "_pasangan": pasangan,
        "_n_salah": sum(pasangan.values()),
    }


def main():
    data = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "S*", "seed_*", "hasil.json"))):
        with open(p) as f:
            data.append(json.load(f))
    if not data:
        print("Tidak ada hasil.json di", os.path.join(ROOT, "results"))
        return 1
    print("run terbaca:", len(data))

    hasil = []
    for d in data:
        m = hitung(d["y_true_test"], d["y_pred_test"], d.get("prob_test"))
        m["skenario"] = d["skenario"]
        m["seed"] = d["seed"]
        hasil.append(m)

    # 1. per run
    kolom = ["skenario", "seed", "accuracy", "precision", "recall", "macro_f1", "roc_auc_macro"]
    with open(os.path.join(ROOT, "metrik_khalid_per_run.csv"), "w") as f:
        f.write(",".join(kolom) + "\n")
        for r in hasil:
            f.write(",".join(str(r[k]) for k in kolom) + "\n")

    # 2. agregat
    agregat = []
    for s in SKENARIO:
        rs = [r for r in hasil if r["skenario"] == s]
        if not rs:
            continue
        a = {"skenario": s, "n_seed": len(rs)}
        for k in kolom[2:]:
            v = [r[k] for r in rs if r[k] is not None]
            a[k] = "%.4f;%.4f" % (st.mean(v), st.stdev(v)) if len(v) > 1 else "%.4f;0" % st.mean(v)
        agregat.append(a)
    with open(os.path.join(ROOT, "metrik_khalid_agregat.csv"), "w") as f:
        kols = ["skenario", "n_seed"] + kolom[2:]
        f.write(",".join(kols) + "\n")
        for a in agregat:
            f.write(",".join(str(a[k]) for k in kols) + "\n")

    print("\n%-4s %-4s %-17s %-17s %-17s %-17s %-17s" %
          ("S", "n", "accuracy", "precision", "recall", "macro_F1", "ROC_AUC"))
    for a in agregat:
        def f(k):
            m, sd = a[k].split(";")
            return "%s±%s" % (m, sd)
        print("%-4s %-4d %-17s %-17s %-17s %-17s %-17s" %
              (a["skenario"], a["n_seed"], f("accuracy"), f("precision"),
               f("recall"), f("macro_f1"), f("roc_auc_macro")))

    # 3. per kelas (format Table V Khalid)
    with open(os.path.join(ROOT, "metrik_khalid_per_kelas.csv"), "w") as f:
        f.write("skenario,kelas,precision,recall,f1,support\n")
        for s in SKENARIO:
            rs = [r for r in hasil if r["skenario"] == s]
            if not rs:
                continue
            for c in CLS:
                pr = st.mean(r["_per_kelas"][c]["precision"] for r in rs)
                rc = st.mean(r["_per_kelas"][c]["recall"] for r in rs)
                f1 = st.mean(r["_per_kelas"][c]["f1"] for r in rs)
                sup = int(st.mean(r["_per_kelas"][c]["support"] for r in rs))
                f.write("%s,%s,%.4f,%.4f,%.4f,%d\n" % (s, c, pr, rc, f1, sup))
    for s in ("S5", "S1"):
        rs = [r for r in hasil if r["skenario"] == s]
        if not rs:
            continue
        print("\nPER KELAS %s (rata-rata %d seed)" % (s, len(rs)))
        print("%-7s %10s %10s %10s" % ("kelas", "precision", "recall", "F1"))
        for c in CLS:
            print("%-7s %10.4f %10.4f %10.4f" %
                  (c, st.mean(r["_per_kelas"][c]["precision"] for r in rs),
                   st.mean(r["_per_kelas"][c]["recall"] for r in rs),
                   st.mean(r["_per_kelas"][c]["f1"] for r in rs)))

    # 4. pasangan salah klasifikasi (error analysis Khalid)
    with open(os.path.join(ROOT, "metrik_khalid_pasangan.csv"), "w") as f:
        f.write("skenario,pasangan,jumlah,persen_dari_semua_kesalahan\n")
        for s in SKENARIO:
            rs = [r for r in hasil if r["skenario"] == s]
            if not rs:
                continue
            tot = {}
            for r in rs:
                for k, v in r["_pasangan"].items():
                    tot[k] = tot.get(k, 0) + v
            semua = sum(tot.values())
            for k, v in sorted(tot.items(), key=lambda x: -x[1])[:5]:
                f.write("%s,%s,%d,%.2f\n" % (s, k, v, 100 * v / semua))
            if s in ("S1", "S5") and semua:
                print("\n5 pasangan salah klasifikasi terbanyak %s (total salah %d):" % (s, semua))
                for k, v in sorted(tot.items(), key=lambda x: -x[1])[:5]:
                    print("   %-10s %5d  (%.1f%%)" % (k, v, 100 * v / semua))

    print("\nsimpan 4 CSV di:", ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
