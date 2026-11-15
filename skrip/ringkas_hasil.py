#!/usr/bin/env python3
"""Ringkas hasil 45 run: rata-rata +/- simpangan baku macro F1 per skenario.

Tanpa dependensi eksternal (stdlib saja). Membaca hasil/results/*/*/hasil.json.
Jalankan:  python3 skrip/ringkas_hasil.py
"""
import glob
import json
import os
import statistics

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    berkas = sorted(glob.glob(os.path.join(AKAR, "hasil", "results", "S*", "seed_*", "hasil.json")))
    per = {}
    durasi = []
    epoch = []
    for p in berkas:
        d = json.load(open(p))
        per.setdefault(d["skenario"], []).append((d["test_macro_f1"], d["test_accuracy"],
                                                  d["val_macro_f1_terbaik"], d["epoch_dijalankan"]))
        durasi.append(d["durasi_detik"])
        epoch.append(d["epoch_dijalankan"])

    print(f"{'Skenario':8s} {'n':>2s} {'macro F1':>16s} {'accuracy':>16s} {'macro F1 val':>16s} {'epoch':>7s}")
    for s in sorted(per):
        v = per[s]
        f1 = [x[0] for x in v]
        ac = [x[1] for x in v]
        va = [x[2] for x in v]
        ep = [x[3] for x in v]
        print(f"{s:8s} {len(v):2d} {statistics.mean(f1):7.4f} +/- {statistics.stdev(f1):.4f} "
              f"{statistics.mean(ac):7.4f} +/- {statistics.stdev(ac):.4f} "
              f"{statistics.mean(va):7.4f} +/- {statistics.stdev(va):.4f} "
              f"{statistics.mean(ep):7.1f}")
    print(f"\ntotal run      : {len(berkas)}")
    print(f"total komputasi: {sum(durasi)/3600:.1f} jam "
          f"({statistics.mean(durasi)/60:.1f} menit per run)")
    print(f"total epoch    : {sum(epoch)} dijalankan "
          f"({statistics.mean(epoch):.1f} per run; maks 50)")

    auc_p = os.path.join(AKAR, "hasil", "auc_per_skenario.json")
    if os.path.exists(auc_p):
        auc = json.load(open(auc_p))
        print("\nROC-AUC makro per skenario:")
        for s in sorted(auc):
            print(f"  {s}: {auc[s]['mean']:.4f} +/- {auc[s]['sd']:.4f}")


if __name__ == "__main__":
    main()
