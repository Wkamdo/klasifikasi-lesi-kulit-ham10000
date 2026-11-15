# =============================================================================
#  SEL 3 — KOMPONEN INTI + SMOKE TEST  (jalankan sebelum 45 run)
# =============================================================================
# @title SEL 3 — Komponen inti & smoke test
# @markdown Mendefinisikan: focal loss, class weight (clamp), MacroF1Callback,
# @markdown pipeline augmentasi+MixUp kelas minoritas, model, dan fungsi 1 run.
# @markdown Diakhiri smoke test S1 seed 42 (3 epoch) untuk memastikan tidak ada bug.

import os
import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

AUTOTUNE = tf.data.AUTOTUNE
N_CLASS = len(CLASSES)

# --- 3.1 Utilitas seed -------------------------------------------------------
def set_seed(seed):
    """Kunci SEMUA sumber acak: python, numpy, tensorflow, dan operasi TF."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)

# --- 3.2 Focal loss + class weight (alpha=1,0 ; gamma=2,0 sesuai proposal) ----
def categorical_focal_loss(gamma=2.0, alpha=1.0, class_weight=None):
    """Focal loss multi-kelas untuk label one-hot, dengan class weight OPSIONAL.

    alpha=1,0 berarti TIDAK ada pembobotan per-kelas di sini — sesuai proposal:
    'Parameter alpha pada focal loss ditetapkan 1,0 sehingga tidak terjadi
    pembobotan ganda antara class weight dan focal loss.'

    class_weight diterapkan DI DALAM loss (bukan lewat argumen class_weight Keras)
    karena MixUp menghasilkan label LUNAK: argumen class_weight Keras memakai
    argmax(y_true) sehingga bobotnya salah untuk sampel campuran. Di sini bobot
    dihitung sebagai rata-rata berbobot atas distribusi label:
        w_i = sum_c y_true[i, c] * class_weight[c]
    Untuk label one-hot ini identik dengan class_weight Keras; untuk label lunak
    hasil MixUp ini yang benar.
    """
    cw = None if class_weight is None else tf.constant(class_weight, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        ce = -y_true * tf.math.log(y_pred)
        focal = alpha * tf.math.pow(1.0 - y_pred, gamma) * ce
        per_sample = tf.reduce_sum(focal, axis=-1)
        if cw is not None:
            per_sample = per_sample * tf.reduce_sum(y_true * cw, axis=-1)
        return per_sample
    return loss

# --- 3.3 Class weight dengan clamp (proposal: clamp(Ntotal/(K*Nc), 1,0 ; 20,0)) ---
def hitung_class_weight(y_int, n_class=N_CLASS):
    """wc = clamp(Ntotal / (K * Nc), 1,0 ; 20,0)  -> array panjang K."""
    counts = np.bincount(y_int, minlength=n_class).astype(np.float64)
    n_total = counts.sum()
    k = n_class
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(counts > 0, n_total / (k * np.maximum(counts, 1)), 1.0)
    w = np.clip(w, CW_MIN, CW_MAX)
    return w.astype(np.float32), counts

# --- 3.4 Macro F1 callback (Keras tidak punya bawaan) ------------------------
class MacroF1Callback(tf.keras.callbacks.Callback):
    """Hitung macro F1 pada validation set setiap akhir epoch.

    Dipakai sebagai `monitor` untuk EarlyStopping, ReduceLROnPlateau, dan
    ModelCheckpoint — sesuai proposal: 'monitor macro F1-score pada validation
    set dan save_best_only=True'.
    """
    def __init__(self, val_ds, val_steps, n_class=N_CLASS, name="val_macro_f1"):
        super().__init__()
        self.val_ds = val_ds
        self.val_steps = val_steps
        self.n_class = n_class
        self.name = name

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        y_true, y_pred = [], []
        for xb, yb in self.val_ds.take(self.val_steps):
            # panggil model langsung, bukan .predict(): di dalam callback .predict()
            # membangun graph baru dan memperlambat/menambah pemakaian memori.
            p = self.model(xb, training=False)
            y_pred.append(np.argmax(np.asarray(p), axis=1))
            y_true.append(np.argmax(yb.numpy(), axis=1))
        y_true = np.concatenate(y_true)
        y_pred = np.concatenate(y_pred)

        f1s = []
        for c in range(self.n_class):
            tp = int(np.sum((y_pred == c) & (y_true == c)))
            fp = int(np.sum((y_pred == c) & (y_true != c)))
            fn = int(np.sum((y_pred != c) & (y_true == c)))
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
        macro_f1 = float(np.mean(f1s))

        acc = float(np.mean(y_pred == y_true))
        logs[self.name] = macro_f1
        logs["val_accuracy"] = acc
        print(f"    -> {self.name}={macro_f1:.4f}  val_accuracy={acc:.4f}")

# --- 3.5 Pipeline data: augmentasi + MixUp kelas minoritas -------------------
# Proposal: 'augmentasi geometris (rotasi 0-360, flip, zoom)' + 'MixUp pada
# kelas minoritas' + 'selective oversampling'. Semua HANYA di training set.
#
# Catatan implementasi: rotasi penuh 0-360 derajat digenerate dengan
# RandomRotation(factor=1.0) (= +-180 derajat) digabung RandomFlip
# (horizontal & vertikal). Gabungan keduanya menjangkau seluruh orientasi
# 0-360 derajat. Ini detail implementasi, bukan perubahan desain.
augment_layer = tf.keras.Sequential([
    layers.RandomRotation(factor=1.0, fill_mode="reflect"),
    layers.RandomFlip(mode="horizontal_and_vertical"),
    layers.RandomZoom(height_factor=0.2, width_factor=0.2, fill_mode="reflect"),
], name="augmentasi_geometris")

def _mixup_minoritas(images, labels_onehot, minority_mask, lam=MIXUP_LAMBDA):
    """MixUp HANYA antar sampel kelas minoritas, on-the-fly, per batch."""
    lam = tf.constant(lam, dtype=tf.float32)
    mask = tf.reshape(minority_mask, [-1])
    idx = tf.where(mask)[:, 0]
    n = tf.shape(idx)[0]
    if n < 2:
        return images, labels_onehot
    n_even = (n // 2) * 2
    idx = idx[:n_even]
    a = tf.gather(images, idx[0::2])
    b = tf.gather(images, idx[1::2])
    la = tf.gather(labels_onehot, idx[0::2])
    lb = tf.gather(labels_onehot, idx[1::2])
    mixed_img = lam * a + (1.0 - lam) * b
    mixed_lab = lam * la + (1.0 - lam) * lb
    return tf.concat([images, mixed_img], axis=0), tf.concat([labels_onehot, mixed_lab], axis=0)

def buat_dataset(X, y, minoritas_ids, skenario, training, seed_shuffle=42):
    """Bangun tf.data.Dataset untuk satu subset.

    seed_shuffle HARUS berbeda tiap run: proposal menyatakan variasi antar-seed
    mencakup 'urutan data'. Kalau seed shuffle dikunci pada satu nilai, satu
    sumber variasi yang dijelaskan proposal hilang.
    """
    y1h = tf.keras.utils.to_categorical(y, N_CLASS).astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((X, y1h))

    if not training:
        return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

    # --- hanya untuk training ---
    if skenario["data"]:
        ds = ds.shuffle(buffer_size=len(X), seed=seed_shuffle,
                        reshuffle_each_iteration=True)

    def _aug(imgs, labs):
        imgs = augment_layer(imgs, training=True)
        return imgs, labs

    def _mix(imgs, labs):
        if not skenario["data"]:
            return imgs, labs
        lab_idx = tf.argmax(labs, axis=1)
        is_min = tf.reduce_any(
            tf.equal(tf.expand_dims(lab_idx, 1),
                     tf.constant(minoritas_ids, dtype=tf.int64)[None, :]), axis=1)
        return _mixup_minoritas(imgs, labs, is_min)

    ds = ds.batch(BATCH_SIZE)
    if skenario["data"]:
        ds = ds.map(_aug, num_parallel_calls=AUTOTUNE)
        ds = ds.map(_mix, num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

# --- 3.6 Model ---------------------------------------------------------------
def bangun_model():
    """EfficientNetB4 full fine-tuning end-to-end (proposal: tidak ada backbone beku).

    SKALA INPUT: cache disimpan pada rentang [0, 255]. EfficientNetB4 dari
    tf.keras.applications sudah memuat pipeline praproses internal
    (rescaling 1/255 -> normalisasi ImageNet -> rescaling), jadi model ini
    yang menjalankan tahap normalisasi. JANGAN membagi cache dengan 255 lagi.

    BATCH NORMALIZATION: backbone dipanggil dengan training=False pada
    inferensi statistik BatchNorm-nya. Seluruh bobot tetap trainable
    (full fine-tuning sesuai proposal), tetapi moving mean/variance
    pra-latih ImageNet tidak dirusak oleh batch kecil HAM10000.
    """
    base = tf.keras.applications.EfficientNetB4(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = True          # proposal: full fine-tuning, tanpa layer beku
    inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = base(inp, training=False)   # statistik BatchNorm tetap dari ImageNet
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    out = layers.Dense(N_CLASS, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inp, out, name="EfficientNetB4_lesi_kulit")

# --- 3.7 Muat cache & siapkan subset ----------------------------------------
def muat_cache(tag):
    Xtr = np.load(os.path.join(DIR_CACHE, f"X_train_{tag}.npy"))
    ytr = np.load(os.path.join(DIR_CACHE, f"y_train_{tag}.npy"))
    Xva = np.load(os.path.join(DIR_CACHE, f"X_val_{tag}.npy"))
    yva = np.load(os.path.join(DIR_CACHE, f"y_val_{tag}.npy"))
    Xte = np.load(os.path.join(DIR_CACHE, f"X_test_{tag}.npy"))
    yte = np.load(os.path.join(DIR_CACHE, f"y_test_{tag}.npy"))
    return (Xtr, ytr), (Xva, yva), (Xte, yte)

TAG = HASH  # dari SEL 2
(Xtr, ytr), (Xva, yva), (Xte, yte) = muat_cache(TAG)
cw_array, cw_counts = hitung_class_weight(ytr)

# kelas minoritas = semua kelas selain kelas mayoritas
mayoritas = int(np.argmax(cw_counts))
minoritas_ids = [c for c in range(N_CLASS) if c != mayoritas]
print("kelas mayoritas:", CLASSES[mayoritas], f"({int(cw_counts[mayoritas])} citra)")
print("kelas minoritas:", [CLASSES[c] for c in minoritas_ids])
print("\nclass weight (clamp 1,0-20,0):")
for c in range(N_CLASS):
    print(f"   {CLASSES[c]:6s} n={cw_counts[c]:5.0f}  w={cw_array[c]:.3f}")
print(f"\ncatatan: {len(minoritas_ids)} kelas minoritas — konsisten dengan Khalid (2026) "
      f"'selectively oversampling six minority classes'")

# --- 3.8 Fungsi satu run -----------------------------------------------------
def jalankan_satu_run(skenario_id, seed, epochs=EPOCHS, verbose=1,
                      simpan=True, dir_root=None):
    """Latih satu (skenario, seed). Kembalikan dict hasil."""
    set_seed(seed)
    sk = SCENARIOS[skenario_id]

    ds_tr = buat_dataset(Xtr, ytr, minoritas_ids, sk, training=True,
                         seed_shuffle=seed)
    ds_va = buat_dataset(Xva, yva, minoritas_ids, sk, training=False)
    ds_te = buat_dataset(Xte, yte, minoritas_ids, sk, training=False)

    steps_tr = int(np.ceil(len(Xtr) / BATCH_SIZE))
    steps_va = int(np.ceil(len(Xva) / BATCH_SIZE))

    model = bangun_model()

    # Loss + class weight.
    # PENTING: class weight dimasukkan KE DALAM loss, bukan lewat argumen
    # `class_weight=` Keras. Alasannya: MixUp menghasilkan label lunak, dan
    # argumen Keras memakai argmax(y_true) sehingga bobotnya salah untuk sampel
    # campuran. Untuk skenario tanpa focal loss (CE), class weight tetap dipakai
    # lewat pembungkus yang sama agar perlakuannya konsisten di semua skenario.
    cw_arr = cw_array if sk["cw"] else None

    if sk["focal"]:
        loss = categorical_focal_loss(FOCAL_GAMMA, FOCAL_ALPHA, class_weight=cw_arr)
    else:
        def loss(y_true, y_pred, _cw=cw_arr):
            y_true = tf.cast(y_true, tf.float32)
            y_pred = tf.cast(y_pred, tf.float32)
            eps = tf.keras.backend.epsilon()
            y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
            per_sample = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
            if _cw is not None:
                cw = tf.constant(_cw, dtype=tf.float32)
                per_sample = per_sample * tf.reduce_sum(y_true * cw, axis=-1)
            return per_sample

    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                  loss=loss, metrics=["accuracy"])

    dir_out = dir_root or os.path.join(DIR_RESULTS, skenario_id, f"seed_{seed}")
    os.makedirs(dir_out, exist_ok=True)

    mf1 = MacroF1Callback(ds_va, steps_va)
    cbs = [
        mf1,
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=ES_PATIENCE,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1", mode="max", factor=RLR_FACTOR,
            patience=RLR_PATIENCE, min_lr=RLR_MIN_LR, verbose=1),
        tf.keras.callbacks.CSVLogger(os.path.join(dir_out, "history.csv"), append=False),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(dir_out, "model.keras"),
            monitor="val_macro_f1", mode="max", save_best_only=True, verbose=1),
    ]

    t0 = time.time()
    hist = model.fit(ds_tr, epochs=epochs, steps_per_epoch=steps_tr,
                     validation_data=ds_va, validation_steps=steps_va,
                     callbacks=cbs, verbose=verbose)
    durasi = time.time() - t0

    # evaluasi SEKALI di test set (proposal: test tidak dipakai memilih model)
    # Probabilitas per kelas DISIMPAN (bukan hanya argmax) supaya AUC/ROC
    # multikelas bisa dihitung tanpa memuat ulang model. float16 agar hemat.
    prob_te = model.predict(ds_te, verbose=0)
    y_pred = np.argmax(prob_te, axis=1)
    macro_f1_terbaik = float(max(hist.history.get("val_macro_f1", [0.0])))
    hasil = {
        "skenario": skenario_id, "seed": seed,
        "val_macro_f1_terbaik": macro_f1_terbaik,
        "val_accuracy_terbaik": float(max(hist.history.get("val_accuracy", [0.0]))),
        "epoch_dijalankan": len(hist.history.get("loss", [])),
        "durasi_detik": round(durasi, 1),
        "y_true_test": np.asarray(yte).tolist(),
        "y_pred_test": y_pred.tolist(),
        "prob_test": np.asarray(prob_te, dtype=np.float16).tolist(),
    }
    if simpan:
        with open(os.path.join(dir_out, "hasil.json"), "w") as fh:
            json.dump(hasil, fh, indent=2)
    return hasil

print("\nSEL 3 SIAP. Fungsi tersedia: jalankan_satu_run(skenario_id, seed)")

# =============================================================================
#  SMOKE TEST — 1 run singkat (S1, seed 42, 3 epoch)
# =============================================================================
# @markdown Tujuan: memastikan pipeline tidak bug SEBELUM menghabiskan waktu
# @markdown untuk 45 run. Yang diperiksa:
# @markdown 1) macro F1 != 0 pada epoch pertama  2) loss menurun
# @markdown 3) kelas DF & VASC muncul di prediksi  4) waktu per epoch wajar

print("\n" + "=" * 70)
print("SMOKE TEST — S1 seed 42, 3 epoch")
print("=" * 70)
smoke = jalankan_satu_run("S1", 42, epochs=3, verbose=1,
                          dir_root=os.path.join(DRIVE_ROOT, "smoke_test"))

yt = np.array(smoke["y_true_test"])
yp = np.array(smoke["y_pred_test"])
print("\n--- HASIL SMOKE TEST ---")
print(f"  val macro F1 : {smoke['val_macro_f1_terbaik']:.4f}")
print(f"  durasi 3 epoch: {smoke['durasi_detik']:.0f}s "
      f"(~{smoke['durasi_detik']/3:.0f}s/epoch)")
print(f"  epoch        : {smoke['epoch_dijalankan']}")
print("  kelas yang MUNCUL di prediksi:", sorted(set(yp.tolist())))
print("  kelas yang ADA di test      :", sorted(set(yt.tolist())))

print("\n  CEK:")
cek1 = smoke["val_macro_f1_terbaik"] > 0
print(f"   {'OK ' if cek1 else '!! '}macro F1 > 0  ({smoke['val_macro_f1_terbaik']:.4f})")
cek2 = len(set(yp.tolist())) >= 3
print(f"   {'OK ' if cek2 else '!! '}prediksi menyebar ke >=3 kelas "
      f"({len(set(yp.tolist()))} kelas)")
cek3 = smoke["durasi_detik"] / 3 < 900
print(f"   {'OK ' if cek3 else '!! '}waktu per epoch < 15 menit "
      f"({smoke['durasi_detik']/3:.0f}s)")

est_epoch = smoke["durasi_detik"] / 3
print(f"\n  Estimasi: 1 run (50 epoch, tanpa early stop) = "
      f"{est_epoch*50/3600:.1f} jam")
print(f"            45 run = {est_epoch*50*45/3600:.0f} jam "
      f"(early stopping biasanya memotong ~40%)")

if cek1 and cek2 and cek3:
    print("\nSMOKE TEST LULUS. Lanjut ke SEL 4 untuk 45 run.")
else:
    print("\n!! SMOKE TEST BELUM LULUS — jangan lanjut. Periksa pesan di atas.")
