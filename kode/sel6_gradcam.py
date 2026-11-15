# =============================================================================
#  SEL 6 — GRAD-CAM  (setelah SEL 5 selesai)
# =============================================================================
# @title SEL 6 — Grad-CAM: visualisasi area fokus model
# @markdown Menghasilkan heatmap Grad-CAM untuk model S5 terbaik.
# @markdown Sesuai proposal: 'Grad-CAM digunakan untuk memvisualisasikan area citra
# @markdown yang berkontribusi terhadap prediksi model, dengan sampel yang mencakup
# @markdown perwakilan setiap kelas lesi.'
# @markdown
# @markdown Layer target: blok konvolusi TERAKHIR EfficientNetB4 (top_activation).

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers

# --- 6.1 Muat model terbaik S5 ------------------------------------------------
# pilih seed dengan val macro F1 tertinggi
kandidat = []
for sd in SEEDS:
    p = os.path.join(DIR_RESULTS, "S5", f"seed_{sd}", "hasil.json")
    m = os.path.join(DIR_RESULTS, "S5", f"seed_{sd}", "model.keras")
    if os.path.exists(p) and os.path.exists(m):
        h = json.load(open(p))
        kandidat.append((h["val_macro_f1_terbaik"], sd, m))

if not kandidat:
    raise SystemExit("Belum ada model S5. Jalankan SEL 4 dulu.")

kandidat.sort(reverse=True)
f1_terbaik, seed_terbaik, path_model = kandidat[0]
print(f"Model S5 terbaik: seed {seed_terbaik} (val macro F1 = {f1_terbaik:.4f})")

model = tf.keras.models.load_model(path_model, compile=False)
print("model dimuat tanpa compile (hanya untuk forward pass Grad-CAM)")

# --- 6.2 Bangun grad_model SATU JALUR ----------------------------------------
# Temuan ARS, TERVERIFIKASI lewat uji langsung:
#   1. Keras 3 tidak punya `layer.output_shape` -> pakai `layer.output.shape`.
#   2. `layer_target.output` dari nested model TIDAK tersambung ke input model
#      luar -> ValueError "Output with path 0 is not connected to inputs".
#   3. Kalau base dipanggil DUA KALI (sekali conv, sekali prediksi),
#      gradient ke conv = None (Grad-CAM tidak mungkin dihitung).
# Solusi: satu sub-model yang mengembalikan [conv, feat] dari SATU pemanggilan,
# lalu head dipasang di atas `feat`. Gradient terbukti mengalir.

base = None
for l in model.layers:
    if isinstance(l, tf.keras.Model):
        base = l
        break
if base is None:
    raise SystemExit("Backbone EfficientNetB4 tidak ditemukan di dalam model.")

layer_target = None
for l in reversed(base.layers):
    shp = getattr(l.output, "shape", None)      # Keras 3: .output.shape
    if shp is not None and len(shp) == 4:
        layer_target = l
        break
if layer_target is None:
    raise SystemExit("Layer konvolusi terakhir tidak ditemukan.")
print("layer target Grad-CAM:", layer_target.name,
      "| output:", layer_target.output.shape)

sub = tf.keras.Model(inputs=base.input,
                     outputs=[layer_target.output, base.output])

head_layers = [l for l in model.layers
               if l is not base and not isinstance(l, tf.keras.InputLayer)]

inp_gc = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
conv_t, feat_t = sub(inp_gc)                 # SATU jalur
t = feat_t
for l in head_layers:
    if isinstance(l, tf.keras.layers.Dropout):
        t = l(t, training=False)
    else:
        try:
            t = l(t)
        except Exception:
            pass
grad_model = tf.keras.Model(inputs=inp_gc, outputs=[conv_t, t])
print("grad_model siap | keluaran:",
      [tuple(x.shape) for x in grad_model.outputs])


# --- 6.3 Fungsi Grad-CAM ------------------------------------------------------
def gradcam(img_batch, kelas=None):
    """Kembalikan (heatmap 224x224 ternormalisasi, kelas terprediksi)."""
    img_batch = np.asarray(img_batch, dtype=np.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_batch, training=False)
        if kelas is None:
            kelas = int(tf.argmax(preds[0]))
        skor = preds[:, kelas]
    grads = tape.gradient(skor, conv_out)
    if grads is None:
        return None, kelas
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
    heat = tf.nn.relu(heat)
    heat = heat / (tf.reduce_max(heat) + tf.keras.backend.epsilon())
    heat = tf.image.resize(heat[..., tf.newaxis], (IMG_SIZE, IMG_SIZE))
    return np.squeeze(heat.numpy()), kelas


# --- 6.4 Pilih sampel: perwakilan setiap kelas --------------------------------
# proposal: 'sampel yang mencakup perwakilan setiap kelas lesi'
print("\nMembuat Grad-CAM untuk perwakilan setiap kelas...")
os.makedirs(DIR_FIGS, exist_ok=True)
n_per_kelas = 2
dibuat = 0

fig, axes = plt.subplots(len(CLASSES), n_per_kelas * 2,
                         figsize=(3.2 * n_per_kelas * 2, 3.2 * len(CLASSES)))
if len(CLASSES) == 1:
    axes = np.array([axes])

for k, nama_kelas in enumerate(CLASSES):
    idx = np.where(yte == k)[0][:n_per_kelas]
    for j, i in enumerate(idx):
        img = Xte[i][np.newaxis, ...].astype(np.float32)
        heat, pred = gradcam(img)
        if heat is None:
            continue
        # panel kiri: citra asli
        ax0 = axes[k][j * 2]
        ax0.imshow(Xte[i])
        ax0.set_title(f"{nama_kelas}\nasli", fontsize=8)
        ax0.axis("off")
        # panel kanan: overlay
        ax1 = axes[k][j * 2 + 1]
        ax1.imshow(Xte[i])
        ax1.imshow(heat, cmap="jet", alpha=0.45)
        benar = "BENAR" if pred == k else f"pred={CLASSES[pred]}"
        ax1.set_title(f"Grad-CAM\n{benar}", fontsize=8)
        ax1.axis("off")
        dibuat += 1

plt.tight_layout()
p_fig = os.path.join(DIR_FIGS, "gradcam_per_kelas.png")
plt.savefig(p_fig, dpi=150, bbox_inches="tight")
plt.close()
print(f"  tersimpan: {p_fig}  ({dibuat} panel)")

# --- 6.5 Grad-CAM untuk model yang SALAH klasifikasi --------------------------
# berguna untuk pembahasan di Bab IV: di mana model keliru memusatkan perhatian
print("\nMembuat Grad-CAM untuk kasus salah klasifikasi...")
y_pred = np.argmax(model.predict(
    tf.data.Dataset.from_tensor_slices(Xte).batch(BATCH_SIZE), verbose=0), axis=1)
salah = np.where(y_pred != yte)[0][:6]
if len(salah):
    fig, axes = plt.subplots(2, len(salah), figsize=(3.0 * len(salah), 6.4))
    if len(salah) == 1:
        axes = axes.reshape(2, 1)
    for j, i in enumerate(salah):
        heat, pred = gradcam(Xte[i][np.newaxis, ...].astype(np.float32))
        axes[0][j].imshow(Xte[i])
        axes[0][j].set_title(f"aktual: {CLASSES[yte[i]]}", fontsize=8)
        axes[0][j].axis("off")
        axes[1][j].imshow(Xte[i])
        if heat is not None:
            axes[1][j].imshow(heat, cmap="jet", alpha=0.45)
        axes[1][j].set_title(f"prediksi: {CLASSES[pred]}", fontsize=8)
        axes[1][j].axis("off")
    plt.tight_layout()
    p2 = os.path.join(DIR_FIGS, "gradcam_salah_klasifikasi.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  tersimpan: {p2}  ({len(salah)} contoh)")
else:
    print("  tidak ada salah klasifikasi pada 6 pertama.")

# --- 6.6 Ringkas untuk Bab IV -------------------------------------------------
print("\n" + "=" * 70)
print("GRAD-CAM SELESAI")
print("=" * 70)
print(f"  Layer target    : {layer_target.name}")
print(f"  Model           : S5 seed {seed_terbaik} (val macro F1 {f1_terbaik:.4f})")
print(f"  Perwakilan kelas: {len(CLASSES)} kelas x {n_per_kelas} sampel")
print(f"  Gambar          : {DIR_FIGS}/gradcam_per_kelas.png")
print(f"                    {DIR_FIGS}/gradcam_salah_klasifikasi.png")
print("""
  Catatan untuk Bab IV: sebutkan layer target yang dipakai
  ('blok konvolusi terakhir EfficientNetB4: %s') supaya klaim
  interpretabilitas bisa direplikasi.""" % layer_target.name)
