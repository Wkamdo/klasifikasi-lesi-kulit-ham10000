#!/usr/bin/env python3
"""
Split HAM10000 pada LEVEL LESI (lesion_id tidak boleh terbelah antar subset).

Pakai:
    python3 split_lesi.py
    python3 split_lesi.py --seed 42 --train 0.8 --val 0.1

Output: tabel siap tempel ke Tabel 3.2 + pemeriksaan kebocoran.
"""
import argparse, csv, collections, os, random, sys

CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset',
                   'HAM10000_metadata.csv')
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--train', type=float, default=0.8)
    ap.add_argument('--val', type=float, default=0.1)
    ap.add_argument('--csv', default=CSV)
    ap.add_argument('--dump', metavar='DIR',
                    help='tulis lesion_id per subset ke DIR/<subset>.txt')
    a = ap.parse_args()
    test_frac = round(1.0 - a.train - a.val, 10)
    if not os.path.exists(a.csv):
        ap.error('berkas metadata tidak ditemukan: %s (pakai --csv PATH)' % a.csv)

    rows = list(csv.DictReader(open(a.csv, encoding='utf-8')))
    les_dx = {}                      # lesion_id -> kelas (asumsi 1 lesi 1 diagnosis)
    for r in rows:
        les_dx.setdefault(r['lesion_id'], r['dx'])
    n_img = len(rows)
    n_les = len(les_dx)

    # ---- LANGKAH 1: bagi DAFTAR LESI (bukan daftar citra), stratified per kelas ----
    rng = random.Random(a.seed)
    by_cls = collections.defaultdict(list)
    for lid, dx in les_dx.items():
        by_cls[dx].append(lid)

    les = {'train': [], 'val': [], 'test': []}
    for c in CLASSES:
        ids = by_cls[c][:]
        rng.shuffle(ids)
        n = len(ids)
        n_tr = int(n * a.train)
        n_va = int(n * a.val)
        les['train'] += ids[:n_tr]
        les['val'] += ids[n_tr:n_tr + n_va]
        les['test'] += ids[n_tr + n_va:]      # sisa masuk test (hindari lesi hilang)

    # ---- LANGKAH 2: SEMUA citra milik lesi ikut subset lesinya ----
    grp = {l: k for k in les for l in les[k]}
    img = {'train': 0, 'val': 0, 'test': 0}
    cls_img = {k: collections.Counter() for k in les}
    for r in rows:
        k = grp[r['lesion_id']]
        img[k] += 1
        cls_img[k][r['dx']] += 1

    # ---- LANGKAH 3: periksa kebocoran (harus nol) ----
    s = {k: set(les[k]) for k in les}
    bocor = (len(s['train'] & s['val']), len(s['train'] & s['test']), len(s['val'] & s['test']))

    # ---- LAPORAN ----
    print(f'seed={a.seed}  proporsi diminta (level lesi)={a.train:.0%}:{a.val:.0%}:{test_frac:.0%}')
    print(f'total: {n_img} citra dari {n_les} lesi  ({n_img/n_les:.3f} citra/lesi)\n')

    print('TABEL 3.2 — siap tempel ke proposal')
    print('-' * 68)
    print(f'{"Subset":12s} {"Jumlah lesi":>12s} {"Jumlah citra":>13s} {"% citra":>9s}')
    for k, label in [('train', 'Training'), ('val', 'Validation'), ('test', 'Testing')]:
        print(f'{label:12s} {len(les[k]):12d} {img[k]:13d} {100*img[k]/n_img:8.2f}%')
    print(f'{"Total":12s} {n_les:12d} {n_img:13d} {100.0:8.2f}%')
    print('-' * 68)
    print(f'CATATAN: proporsi citra = {100*img["train"]/n_img:.2f}% / '
          f'{100*img["val"]/n_img:.2f}% / {100*img["test"]/n_img:.2f}% '
          '-> TIDAK persis 80:10:10 karena jumlah citra per lesi berbeda-beda.')

    print(f'\nCEK KEBOCORAN  train&val={bocor[0]}  train&test={bocor[1]}  val&test={bocor[2]}'
          f'  -> {"BERSIH" if sum(bocor) == 0 else "MASIH BOCOR"}')

    print('\nKOMPOSISI KELAS PER SUBSET (jumlah citra)')
    print('-' * 68)
    print(f'{"kelas":7s} {"train":>8s} {"val":>8s} {"test":>8s} {"total":>8s}')
    for c in CLASSES:
        v = [cls_img[k][c] for k in ('train', 'val', 'test')]
        print(f'{c:7s} {v[0]:8d} {v[1]:8d} {v[2]:8d} {sum(v):8d}')
    print('-' * 68)

    kecil = [c for c in CLASSES if cls_img['test'][c] < 15]
    if kecil:
        print(f'\nPERHATIAN: kelas {", ".join(kecil)} punya <15 citra di test set.')
        print('  Metrik kelas ini punya interval kepercayaan sangat lebar -> sebut sebagai limitasi.')

    if a.dump:
        import json
        os.makedirs(a.dump, exist_ok=True)
        for k in ('train', 'val', 'test'):
            with open(os.path.join(a.dump, k + '.txt'), 'w') as f:
                f.write('\n'.join(les[k]) + '\n')
        with open(os.path.join(a.dump, 'split.json'), 'w') as f:
            json.dump({'seed': a.seed, 'train': a.train, 'val': a.val,
                       'lesion_ids': {k: les[k] for k in les}}, f, indent=1)
        print(f'\nDUMP: {len(les["train"])+len(les["val"])+len(les["test"])} lesion_id ditulis ke {a.dump}/')

    print(f'\n[reproduksi] random.seed({a.seed}) lalu bagi daftar lesion_id per kelas '
          f'stratified {a.train:.0%}:{a.val:.0%}:{test_frac:.0%}')


if __name__ == '__main__':
    sys.exit(main())
