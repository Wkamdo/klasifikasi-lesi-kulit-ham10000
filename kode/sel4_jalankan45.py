# =============================================================================
#  SEL 4 — 45 RUN PENUH  (5 skenario x 9 seed)
# =============================================================================
# @title SEL 4 — Jalankan 45 run
# @markdown Menjalankan seluruh kombinasi. Hasil disimpan ke Drive per run,
# @markdown jadi kalau Colab terputus tinggal jalankan ulang sel ini —
# @markdown run yang sudah selesai otomatis dilewati.
# @markdown
# @markdown Karena Colab gratis dibatasi waktu, disarankan jalankan per-batch:
# @markdown set SKENARIO_SAJA atau SEED_SAJA di bawah.

# @markdown ### Pengaturan (ubah kalau mau jalan sebagian)
SKENARIO_SAJA = ""       # kosong = semua; isi mis. "S1" untuk hanya S1
SEED_SAJA = []           # kosong = semua; isi mis. [42, 1337]
LEWATI_YANG_SUDAH = True  # True = run yang sudah ada hasil.json-nya dilewati

import os
import json
import time
import numpy as np

skenario_list = [SKENARIO_SAJA] if SKENARIO_SAJA else list(SCENARIOS.keys())
seed_list = SEED_SAJA if SEED_SAJA else SEEDS
total = len(skenario_list) * len(seed_list)

print("=" * 70)
print(f"RENCANA: {len(skenario_list)} skenario x {len(seed_list)} seed = {total} run")
print("=" * 70)
for s in skenario_list:
    print(f"  {s}: {SCENARIOS[s]['nama']}")
print()

ringkasan = []
dilewati = 0
gagal = []
t_mulai_semua = time.time()

for i, sid in enumerate(skenario_list, 1):
    for j, sd in enumerate(seed_list, 1):
        dir_out = os.path.join(DIR_RESULTS, sid, f"seed_{sd}")
        f_hasil = os.path.join(dir_out, "hasil.json")
        n_ke = (i - 1) * len(seed_list) + j

        if LEWATI_YANG_SUDAH and os.path.exists(f_hasil):
            try:
                ringkasan.append(json.load(open(f_hasil)))
                dilewati += 1
                print(f"[{n_ke}/{total}] {sid} seed {sd} — SUDAH ADA, dilewati")
                continue
            except Exception:
                pass

        # run yang sebelumnya GAGAL: hapus penandanya lalu coba ulang,
        # supaya tidak dianggap selesai dan penanda basi tidak menumpuk
        f_gagal = os.path.join(dir_out, "GAGAL.json")
        if os.path.exists(f_gagal):
            try:
                info = json.load(open(f_gagal))
                print(f"[{n_ke}/{total}] {sid} seed {sd} — percobaan ulang "
                      f"(sebelumnya gagal: {str(info.get('error'))[:70]})")
            except Exception:
                pass
            os.remove(f_gagal)

        print("\n" + "=" * 70)
        print(f"[{n_ke}/{total}] {sid} seed {sd} — {SCENARIOS[sid]['nama']}")
        print("=" * 70)
        try:
            h = jalankan_satu_run(sid, sd, epochs=EPOCHS, verbose=1)
            ringkasan.append(h)
            print(f"    SELESAI: val macro F1 = {h['val_macro_f1_terbaik']:.4f} "
                  f"| {h['durasi_detik']/60:.1f} menit | {h['epoch_dijalankan']} epoch")
        except Exception as e:
            print(f"    !! GAGAL: {type(e).__name__}: {str(e)[:300]}")
            gagal.append({"skenario": sid, "seed": sd, "error": str(e)[:300]})
            # simpan kegagalan supaya tidak diulang terus
            os.makedirs(dir_out, exist_ok=True)
            json.dump({"skenario": sid, "seed": sd, "gagal": True,
                       "error": str(e)[:300]},
                      open(os.path.join(dir_out, "GAGAL.json"), "w"), indent=2)

# --- rekap -------------------------------------------------------------------
print("\n" + "=" * 70)
print("REKAP")
print("=" * 70)
print(f"  berhasil : {len([r for r in ringkasan if 'val_macro_f1_terbaik' in r])}")
print(f"  dilewati : {dilewati}")
print(f"  gagal    : {len(gagal)}")
print(f"  total waktu: {(time.time()-t_mulai_semua)/3600:.1f} jam")

if ringkasan:
    print("\n  val macro F1 per skenario:")
    for sid in sorted(set(r["skenario"] for r in ringkasan
                          if "val_macro_f1_terbaik" in r)):
        vals = [r["val_macro_f1_terbaik"] for r in ringkasan
                if r.get("skenario") == sid and "val_macro_f1_terbaik" in r]
        print(f"    {sid}: n={len(vals)}  mean={np.mean(vals):.4f}  "
              f"sd={np.std(vals, ddof=1) if len(vals) > 1 else 0:.4f}  "
              f"min={np.min(vals):.4f}  max={np.max(vals):.4f}")

if gagal:
    print("\n  RUN GAGAL (perlu diulang):")
    for g in gagal:
        print(f"    {g['skenario']} seed {g['seed']}: {g['error'][:120]}")

# simpan rekap ke Drive
with open(os.path.join(DRIVE_ROOT, "rekap_pelatihan.json"), "w") as fh:
    json.dump({"ringkasan": [{k: v for k, v in r.items()
                              if not k.startswith("y_")} for r in ringkasan],
               "gagal": gagal}, fh, indent=2)
print("\nRekap disimpan ke:", os.path.join(DRIVE_ROOT, "rekap_pelatihan.json"))
print("Lanjut ke SEL 5 (analisis statistik) setelah semua 45 run selesai.")
