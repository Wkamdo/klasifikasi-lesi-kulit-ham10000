#!/usr/bin/env python3
"""Uji integritas hasil: hitung ulang metrik dari label prediksi mentah.

Menjawab pertanyaan penguji "angka di lampiran itu dari mana?". Setiap
hasil/results/<S>/seed_<n>/hasil.json memuat y_true_test, y_pred_test, dan
prob_test. Skrip ini menghitung ulang macro F1 dan accuracy dari label tersebut
tanpa scikit-learn, lalu membandingkan dengan nilai tersimpan.

Jalankan:  python3 skrip/verifikasi_metrik.py
Keluaran:  ringkasan + exit code 0 kalau semua run konsisten, 1 kalau ada yang tidak.
"""
import json
import glob
import os
import sys

KELAS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
N_TEST = 1014


def macro_f1(y_true, y_pred, n_kelas):
    f1 = []
    for c in range(n_kelas):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1) / len(f1)


def main():
    pola = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "hasil", "results", "S*", "seed_*", "hasil.json")
    berkas = sorted(glob.glob(pola))
    if not berkas:
        print("TIDAK ADA hasil.json di", pola)
        return 1

    gagal = []
    per_skenario = {}
    for p in berkas:
        d = json.load(open(p))
        s, seed = d["skenario"], d["seed"]
        y_true, y_pred = d["y_true_test"], d["y_pred_test"]
        prob = d.get("prob_test") or []

        f1 = macro_f1(y_true, y_pred, len(KELAS))
        acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)

        alasan = []
        if len(y_true) != N_TEST:
            alasan.append(f"panjang y_true={len(y_true)} (harus {N_TEST})")
        if len(y_true) != len(y_pred):
            alasan.append("panjang y_true != y_pred")
        if prob and len(prob) != N_TEST:
            alasan.append(f"panjang prob_test={len(prob)}")
        if prob and len(prob[0]) != len(KELAS):
            alasan.append(f"lebar prob_test={len(prob[0])} (harus {len(KELAS)})")
        if abs(f1 - d["test_macro_f1"]) > 1e-9:
            alasan.append(f"macro F1 hitung ulang {f1:.6f} != tersimpan {d['test_macro_f1']:.6f}")
        if abs(acc - d["test_accuracy"]) > 1e-9:
            alasan.append(f"accuracy hitung ulang {acc:.6f} != tersimpan {d['test_accuracy']:.6f}")
        if d["epoch_terbaik"] > d["epoch_dijalankan"]:
            alasan.append("epoch_terbaik > epoch_dijalankan")
        if alasan:
            gagal.append((p, alasan))
        per_skenario.setdefault(s, []).append(d["test_macro_f1"])

    print(f"run diperiksa : {len(berkas)}")
    print(f"skenario      : " + ", ".join(f"{k}={len(v)}" for k, v in sorted(per_skenario.items())))
    print(f"uji lulus     : {len(berkas) - len(gagal)}/{len(berkas)}")
    for p, alasan in gagal:
        print("  GAGAL", os.path.relpath(p), "->", "; ".join(alasan))
    print("KESIMPULAN:", "SEMUA KONSISTEN — metrik turunan dari prediksi mentah, bukan tempelan"
          if not gagal else "ADA KETIDAKKONSISTENAN")
    return 0 if not gagal else 1


if __name__ == "__main__":
    sys.exit(main())
