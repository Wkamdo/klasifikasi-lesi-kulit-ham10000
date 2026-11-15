"""Satu run pelatihan SKRIPSI (EfficientNetB4 / HAM10000) — DIJALANKAN SEBAGAI PROSES TERPISAH.

Kenapa proses terpisah: TensorFlow + XLA tidak melepaskan graph, bobot, dan cluster
terkompilasi walau `keras.backend.clear_session()` dipanggil. Terukur pada 23 Okt:
RSS naik ~4 GB tiap run (8.9 -> 13.2 -> 17.3 -> 21.0 -> 25.0 -> 28.3 GB) dan kernel
dibunuh OOM di run ke-6, walau RAM host 30 GB. Satu-satunya cara yang pasti: tiap run
di proses sendiri, sehingga OS merebut kembali seluruh memori saat proses keluar.

Pemakaian:
    python skripsi_run.py <SKENARIO> <SEED> [--epochs N] [--root DIR] [--tag HASH]
                          [--out DIR] [--gagal-ditulis]

Keluar dengan kode 0 kalau berhasil, 1 kalau gagal (GAGAL.json ditulis).
"""

import argparse
import datetime as _dt
import gc
import glob
import json
import os
import random
import sys
import time

# Konfigurasi (SEMUA dari proposal — jangan diubah tanpa mengubah proposal)
IMG_SIZE = 224
BATCH_SIZE = 32
EVAL_BATCH = 8          # batch untuk validasi/test (hemat VRAM, hasil identik)
EPOCHS = 50
LEARNING_RATE = 1e-4
DROPOUT_RATE = 0.5
ES_PATIENCE = 10
RLR_FACTOR = 0.5
RLR_PATIENCE = 5
RLR_MIN_LR = 1e-6
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 1.0
MIXUP_LAMBDA = 0.2
CW_MIN, CW_MAX = 1.0, 20.0
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SCENARIOS = {
    "S1": dict(data=False, cw=False, focal=False,
               nama="Baseline EfficientNetB4 (tanpa penanganan imbalance)"),
    "S2": dict(data=True,  cw=False, focal=False,
               nama="+ Augmentasi + Oversampling (data-level)"),
    "S3": dict(data=True,  cw=True,  focal=False,
               nama="+ Class Weight"),
    "S4": dict(data=True,  cw=False, focal=True,
               nama="+ Focal Loss"),
    "S5": dict(data=True,  cw=True,  focal=True,
               nama="+ Class Weight + Focal Loss (utama)"),
}
VERSI_KODE = "rev2-20261021"   # identitas PIPELINE (tidak berubah)
RUNNER = "proc-20261023"      # identitas CARA MENJALANKAN (proses terpisah)

def _rss_gb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2 ** 30
    except Exception:
        return float("nan")

def set_seed(seed):
    """Kunci semua sumber acak: python, numpy, tensorflow."""
    import numpy as np
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)

def categorical_focal_loss(gamma=2.0, alpha=1.0, class_weight=None):
    """Focal loss multi-kelas untuk label one-hot, class weight OPSIONAL.

    alpha=1,0 berarti tidak ada pembobotan per-kelas di sini (sesuai proposal:
    hindari pembobotan ganda dengan class weight). class weight diterapkan DI DALAM
    loss karena MixUp menghasilkan label LUNAK, sedangkan argumen `class_weight=`
    milik Keras memakai argmax(y_true) sehingga salah untuk sampel campuran.
    """
    import tensorflow as tf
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

def hitung_class_weight(y_int, n_class=len(CLASSES)):
    """wc = clamp(Ntotal / (K * Nc), 1,0 ; 20,0)."""
    import numpy as np
    counts = np.bincount(y_int, minlength=n_class).astype(np.float64)
    n_total = counts.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(counts > 0, n_total / (n_class * np.maximum(counts, 1)), 1.0)
    w = np.clip(w, CW_MIN, CW_MAX)
    return w.astype(np.float32), counts


def _loss_ce(class_weight=None):
    """Cross-entropy per sampel (label one-hot/lunak), class weight OPSIONAL."""
    import tensorflow as tf

    def loss(y_true, y_pred, _cw=class_weight):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        per_sample = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
        if _cw is not None:
            cw = tf.constant(_cw, dtype=tf.float32)
            per_sample = per_sample * tf.reduce_sum(y_true * cw, axis=-1)
        return per_sample

    return loss


def cek_loss_semua():
    """Uji murah 4 fungsi loss pada label lunak (tanpa GPU, ~40 detik).

    Jalur S3 (CE+class weight) dan S4/S5 (focal) belum pernah dieksekusi di
    sesi mana pun; salah di sini = 10 jam GPU hangus.
    """
    import numpy as np
    import tensorflow as tf

    n, k = 8, len(CLASSES)
    rng = np.random.default_rng(0)
    y_true = tf.constant(rng.dirichlet(np.ones(k), size=n).astype("float32"))
    y_pred = tf.constant(rng.dirichlet(np.ones(k), size=n).astype("float32"))
    cw = np.linspace(1.0, 12.0, k).astype("float32")
    ok = True
    for nama, fn in (("S2 CE", _loss_ce(None)),
                     ("S3 CE + class weight", _loss_ce(cw)),
                     ("S4 focal", categorical_focal_loss(FOCAL_GAMMA, FOCAL_ALPHA)),
                     ("S5 focal + class weight",
                      categorical_focal_loss(FOCAL_GAMMA, FOCAL_ALPHA, cw))):
        v = np.asarray(fn(y_true, y_pred))
        bagus = bool(np.all(np.isfinite(v))) and v.size == n
        ok = ok and bagus
        print("  %-24s -> %-5s (rata-rata %.4f)"
              % (nama, "OK" if bagus else "GAGAL", float(np.mean(v))))
    return 0 if ok else 1

def _mixup_minoritas(images, labels_onehot, minority_mask, lam=MIXUP_LAMBDA):
    """MixUp hanya antar sampel kelas minoritas, on-the-fly per batch."""
    import tensorflow as tf
    # Augmentasi mewarisi dtype komputasi global (mixed_float16) sedangkan
    # lam/label float32 -> "Mul" float16 x float32 = TypeError (terjadi 24 Okt).
    # Paksa float32 supaya pipeline stabil apa pun policy-nya.
    images = tf.cast(images, tf.float32)
    labels_onehot = tf.cast(labels_onehot, tf.float32)
    lam = tf.constant(lam, dtype=tf.float32)
    mask = tf.reshape(minority_mask, [-1])
    idx = tf.where(mask)[:, 0]
    n = tf.shape(idx)[0]
    if n < 2:
        return images, labels_onehot
    idx = idx[:(n // 2) * 2]
    a, b = tf.gather(images, idx[0::2]), tf.gather(images, idx[1::2])
    la, lb = tf.gather(labels_onehot, idx[0::2]), tf.gather(labels_onehot, idx[1::2])
    mixed_img = lam * a + (1.0 - lam) * b
    mixed_lab = lam * la + (1.0 - lam) * lb
    return (tf.concat([images, mixed_img], axis=0),
            tf.concat([labels_onehot, mixed_lab], axis=0))

def buat_dataset(X, y, minoritas_ids, skenario, training, seed_shuffle=42,
                 batch=None):
    """Bangun tf.data.Dataset untuk satu subset.

    Urutan wajib: shuffle -> cast float32 -> augmentasi -> batch -> mixup.
    Kalau cast dilakukan sebelum shuffle, buffer shuffle berisi 8.018 citra
    float32 (~4,5 GiB) dan proses dibunuh OOM.
    """
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras import layers

    autotune = tf.data.AUTOTUNE
    batch = batch or BATCH_SIZE
    n_class = len(CLASSES)
    y1h = tf.keras.utils.to_categorical(np.asarray(y), n_class).astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((X, y1h))

    if not training:
        ds = ds.map(lambda x, t: (tf.cast(x, tf.float32), t),
                    num_parallel_calls=autotune)
        return ds.batch(batch).prefetch(autotune)

    ds = ds.shuffle(buffer_size=len(X), seed=seed_shuffle,
                    reshuffle_each_iteration=True)
    ds = ds.map(lambda x, t: (tf.cast(x, tf.float32), t),
                num_parallel_calls=autotune)

    if skenario["data"]:
        aug = tf.keras.Sequential([
            layers.RandomRotation(factor=1.0, fill_mode="reflect",
                                  seed=seed_shuffle),
            layers.RandomFlip(mode="horizontal_and_vertical",
                              seed=seed_shuffle + 1),
            layers.RandomZoom(height_factor=0.2, width_factor=0.2,
                              fill_mode="reflect",
                              seed=seed_shuffle + 2),
        ], name="augmentasi_%d" % seed_shuffle)

        def _aug(imgs, labs):
            # Keluaran layer augmentasi mengikuti global policy (mixed_float16);
            # kembalikan ke float32 supaya setipe dengan MixUp dan input model.
            return tf.cast(aug(imgs, training=True), tf.float32), labs

        ds = ds.map(_aug, num_parallel_calls=autotune)

    def _mix(imgs, labs):
        if not skenario["data"]:
            return imgs, labs
        lab_idx = tf.argmax(labs, axis=1)
        is_min = tf.reduce_any(
            tf.equal(tf.expand_dims(lab_idx, 1),
                     tf.constant(minoritas_ids, dtype=tf.int64)[None, :]), axis=1)
        return _mixup_minoritas(imgs, labs, is_min)

    ds = ds.batch(batch)
    if skenario["data"]:
        ds = ds.map(_mix, num_parallel_calls=autotune)
    return ds.prefetch(autotune)

def bangun_model():
    """EfficientNetB4 full fine-tuning.

    Input cache tetap 0-255: EfficientNetB4 dari tf.keras.applications sudah
    memuat rescaling 1/255 + normalisasi ImageNet internal, jadi JANGAN dibagi
    255 lagi. BatchNorm backbone dipanggil training=False agar moving mean/
    variance pra-latih tidak dirusak batch kecil HAM10000, sementara seluruh
    bobot tetap trainable (full fine-tuning sesuai proposal).
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    base = tf.keras.applications.EfficientNetB4(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = True
    inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT_RATE)(x)
    out = layers.Dense(len(CLASSES), activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inp, out, name="EfficientNetB4_lesi_kulit")

def buat_macro_f1_callback():
    """Callback macro F1 pada validation set (Keras tidak punya bawaan)."""
    import numpy as np
    import tensorflow as tf

    class MacroF1Callback(tf.keras.callbacks.Callback):
        def __init__(self, val_ds, val_steps, n_class=len(CLASSES),
                     name="val_macro_f1"):
            super().__init__()
            self.val_ds, self.val_steps = val_ds, val_steps
            self.n_class, self.name = n_class, name
            self.best_f1 = -1.0
            self.best_acc = float("nan")
            self.best_epoch = 0

        def on_epoch_end(self, epoch, logs=None):
            logs = logs if logs is not None else {}
            y_true, y_pred = [], []
            for xb, yb in self.val_ds.take(self.val_steps):
                p = self.model(xb, training=False)   # bukan .predict(): hemat graph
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
            if macro_f1 > self.best_f1:
                self.best_f1, self.best_acc = macro_f1, acc
                self.best_epoch = int(epoch) + 1
            print("    -> %s=%.4f  val_accuracy=%.4f" % (self.name, macro_f1, acc))

    return MacroF1Callback

def deteksi_tag(dir_cache):
    """Cari tag cache dari nama file (harus tepat satu)."""
    import glob
    pola = os.path.join(dir_cache, "X_train_*.npy")
    kandidat = sorted(glob.glob(pola))
    if len(kandidat) != 1:
        raise SystemExit(
            "Cache tidak jelas: %d file cocok %s. Jalankan SEL 2 dulu."
            % (len(kandidat), pola))
    nama = os.path.basename(kandidat[0])
    return nama[len("X_train_"):-len(".npy")]

def muat_cache(dir_cache, tag):
    """Muat cache uint8 + validasi konsistensi X/y."""
    import numpy as np
    def _muat(nama):
        p = os.path.join(dir_cache, "%s_%s.npy" % (nama, tag))
        if not os.path.exists(p):
            raise SystemExit("Cache tidak ada: %s\nJalankan SEL 2 dulu." % p)
        return np.load(p)
    Xtr, ytr = _muat("X_train"), _muat("y_train")
    Xva, yva = _muat("X_val"), _muat("y_val")
    Xte, yte = _muat("X_test"), _muat("y_test")
    for nama, X, y in (("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)):
        if len(X) != len(y):
            raise SystemExit("Cache %s tidak konsisten: X %d vs y %d."
                             % (nama, len(X), len(y)))
    print("  cache dimuat: train %d | val %d | test %d | dtype %s"
          % (len(Xtr), len(Xva), len(Xte), Xtr.dtype), flush=True)
    return (Xtr, ytr), (Xva, yva), (Xte, yte)

def tulis_json(obj, path):
    """Tulis .tmp lalu os.replace: proses yang mati tidak meninggalkan JSON terpotong."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)

def s5_pantas_disimpan(akar, dir_out, f1_sekarang):
    """True kalau run S5 ini mengalahkan val macro-F1 S5 lain yang sudah ada.

    Dipakai supaya hanya satu model S5 (yang terbaik) hidup di results/, karena
    SEL 6 (Grad-CAM) hanya membutuhkan satu model dan tiap berkas ~74 MB.
    """
    lain = []
    for d in glob.glob(os.path.join(akar, "results", "S5", "seed_*")):
        if os.path.abspath(d) == os.path.abspath(dir_out):
            continue
        p = os.path.join(d, "hasil.json")
        if os.path.exists(p):
            try:
                lain.append(float(json.load(open(p))["val_macro_f1_terbaik"]))
            except (ValueError, KeyError, OSError):
                pass
    return not lain or f1_sekarang > max(lain)


def ada_bobot_s5_lain(akar, dir_out):
    """True kalau ada bobot S5 milik seed lain di results/."""
    for f in glob.glob(os.path.join(akar, "results", "S5", "seed_*",
                                    "model.weights.h5")):
        if os.path.abspath(os.path.dirname(f)) != os.path.abspath(dir_out):
            return True
    return False


def putuskan_simpan_bobot(skenario_id, dir_out, akar, f1_sekarang, ada_berkas):
    """True kalau bobot run ini dipertahankan di results/.

    Hanya S5 yang disimpan (SEL 6/Grad-CAM memakainya). Skenario lain bobotnya
    dihapus: 337 MB/run, 45 run = ~15 GB.

    Jaring pengaman: kalau belum ada bobot S5 sama sekali, simpan walau kalah.
    Tanpa ini, run S5 terbaik yang bobotnya hilang (push gagal / sesi mati) akan
    membuat SEL 6 tidak punya model selamanya, karena semua run berikutnya kalah.
    """
    if skenario_id != "S5" or not ada_berkas:
        return False
    if not ada_bobot_s5_lain(akar, dir_out):
        return True
    return s5_pantas_disimpan(akar, dir_out, f1_sekarang)


def kelola_bobot(skenario_id, dir_out, akar, f1_sekarang):
    """Simpan atau hapus bobot run ini. Kembalikan True kalau dipertahankan.

    Hanya bobot S5 terbaik yang tinggal di results/ karena SEL 6 (Grad-CAM)
    memuatnya lewat bangun_model() + load_weights(). Bobot run lain (337 MB
    masing-masing) langsung dibuang supaya /kaggle/working tidak meledak.
    """
    p_w = os.path.join(dir_out, "model.weights.h5")
    simpan = putuskan_simpan_bobot(skenario_id, dir_out, akar, f1_sekarang,
                                   os.path.exists(p_w))
    if simpan:
        bersihkan_model_s5_lama(akar, dir_out)
        print(f"    [model] bobot S5 terbaik dipertahankan "
              f"({os.path.getsize(p_w) / 2**20:.0f} MB)")
    elif os.path.exists(p_w):
        try:
            os.remove(p_w)
        except OSError:
            pass
    return simpan


def bersihkan_model_s5_lama(akar, dir_out):
    """Hapus bobot S5 milik seed lain (yang sudah kalah)."""
    for f in glob.glob(os.path.join(akar, "results", "S5", "seed_*",
                                    "model.weights.h5")):
        if os.path.abspath(os.path.dirname(f)) != os.path.abspath(dir_out):
            try:
                os.remove(f)
            except OSError:
                pass


def jalankan(skenario_id, seed, epochs, dir_cache, dir_out, tag, akar=None):
    """Latih satu (skenario, seed) lalu tulis hasil.json. Kembalikan dict hasil."""
    if akar is None:      # dipanggil tanpa akar eksplisit: turunkan dari dir_out
        akar = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(dir_out))))
    import numpy as np
    import tensorflow as tf

    sk = SCENARIOS[skenario_id]
    print("=" * 70, flush=True)
    print("%s seed %d — %s" % (skenario_id, seed, sk["nama"]), flush=True)
    print("  proses PID %d | RSS awal %.1f GB" % (os.getpid(), _rss_gb()), flush=True)
    print("=" * 70, flush=True)

    set_seed(seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = muat_cache(dir_cache, tag)
    cw_array, cw_counts = hitung_class_weight(ytr)
    mayoritas = int(np.argmax(cw_counts))
    minoritas_ids = [c for c in range(len(CLASSES)) if c != mayoritas]
    print("  mayoritas %s (%d citra) | minoritas %s"
          % (CLASSES[mayoritas], int(cw_counts[mayoritas]),
             [CLASSES[c] for c in minoritas_ids]), flush=True)

    ds_tr = buat_dataset(Xtr, ytr, minoritas_ids, sk, training=True,
                         seed_shuffle=seed)
    # Evaluasi (val + test) memakai batch kecil: T4 15 GB tidak cukup untuk
    # graph latihan batch 32 DITAMBAH graph inferensi batch 32 di epoch-end
    # (ResourceExhaustedError di BatchNormalization, 23 Okt). BatchNorm saat
    # inference memakai moving statistics, jadi hasil per sampel TIDAK berubah
    # oleh ukuran batch -> nilai F1/akurasi identik.
    ds_va = buat_dataset(Xva, yva, minoritas_ids, sk, training=False,
                         batch=EVAL_BATCH)
    ds_te = buat_dataset(Xte, yte, minoritas_ids, sk, training=False,
                         batch=EVAL_BATCH)
    steps_tr = int(np.ceil(len(Xtr) / BATCH_SIZE))
    steps_va = int(np.ceil(len(Xva) / EVAL_BATCH))

    model = bangun_model()
    cw_arr = np.asarray(cw_array) if sk["cw"] else None
    if sk["focal"]:
        loss = categorical_focal_loss(FOCAL_GAMMA, FOCAL_ALPHA, class_weight=cw_arr)
    else:
        loss = _loss_ce(cw_arr)

    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                  loss=loss, metrics=["accuracy"])

    os.makedirs(dir_out, exist_ok=True)
    mf1 = buat_macro_f1_callback()(ds_va, steps_va)
    cbs = [
        mf1,
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=ES_PATIENCE,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1", mode="max", factor=RLR_FACTOR,
            patience=RLR_PATIENCE, min_lr=RLR_MIN_LR, verbose=1),
        tf.keras.callbacks.CSVLogger(os.path.join(dir_out, "history.csv"),
                                     append=False),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(dir_out, "model.weights.h5"),
            monitor="val_macro_f1", mode="max", save_best_only=True,
            save_weights_only=True, verbose=1),
    ]

    t0 = time.time()
    # Tanpa validation_data: validasi dijalankan SEKALI oleh MacroF1Callback
    # (batch kecil). Dua graph inferensi (Keras + callback) tidak muat di T4.
    hist = model.fit(ds_tr, epochs=epochs, steps_per_epoch=steps_tr,
                     callbacks=cbs, verbose=2)   # 2 = satu baris/epoch, log tidak kebanjiran
    durasi = time.time() - t0

    prob_te = model.predict(ds_te, verbose=0)
    y_pred = np.argmax(prob_te, axis=1)
    y_true_te = np.asarray(yte)
    macro_f1_terbaik = float(max(hist.history.get("val_macro_f1", [0.0])))

    from sklearn.metrics import f1_score as _f1, accuracy_score as _acc
    test_macro_f1 = float(_f1(y_true_te, y_pred, average="macro",
                              labels=list(range(len(CLASSES))), zero_division=0))
    test_acc = float(_acc(y_true_te, y_pred))

    # --- simpan model hanya kalau dipakai (hemat ~337 MB/run di /kaggle/working) ---
    # ModelCheckpoint menulis model.weights.h5 tiap epoch terbaik. Setelah fit selesai,
    # EarlyStopping sudah mengembalikan bobot epoch terbaik ke memori, jadi berkas itu
    # tidak diperlukan lagi — kecuali sebagai sumber model untuk SEL 6 (Grad-CAM), yang
    # hanya memakai S5 terbaik. Tanpa pemangkasan ini 45 run = ~15 GB di /kaggle/working.
    # Bobot S5 terbaik TIDAK dihapus: SEL 6 memuatnya lewat bangun_model()+load_weights.
    kelola_bobot(skenario_id, dir_out, akar, macro_f1_terbaik)

    p_min = float(np.mean(np.isin(np.asarray(ytr), minoritas_ids)))
    batch_efektif = (float(BATCH_SIZE + int(BATCH_SIZE * p_min) // 2)
                     if sk["data"] else float(BATCH_SIZE))

    hasil = {
        "skenario": skenario_id, "seed": seed,
        "val_macro_f1_terbaik": macro_f1_terbaik,
        "val_accuracy_terbaik": float(mf1.best_acc),
        "epoch_terbaik": int(mf1.best_epoch),
        "epoch_dijalankan": len(hist.history.get("loss", [])),
        "test_macro_f1": test_macro_f1,
        "test_accuracy": test_acc,
        "batch_efektif": batch_efektif,
        "durasi_detik": round(durasi, 1),
        "waktu_selesai": _dt.datetime.now().isoformat(timespec="seconds"),
        "konfig": {"versi_kode": VERSI_KODE, "img_size": IMG_SIZE,
                   "batch": BATCH_SIZE, "epochs": EPOCHS, "tag_cache": tag,
                   "focal_gamma": FOCAL_GAMMA, "mixup_lambda": MIXUP_LAMBDA,
                   "cw_clamp": [CW_MIN, CW_MAX], "skenario": dict(sk),
                   "runner": RUNNER},
        "y_true_test": y_true_te.tolist(),
        "y_pred_test": y_pred.tolist(),
        "prob_test": np.asarray(prob_te, dtype=np.float16).tolist(),
    }
    tulis_json(hasil, os.path.join(dir_out, "hasil.json"))
    print("    SELESAI: val macro F1 = %.4f | %.1f menit | %d epoch | RSS akhir %.1f GB"
          % (macro_f1_terbaik, durasi / 60, hasil["epoch_dijalankan"], _rss_gb()),
          flush=True)
    return hasil

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("skenario", nargs="?", default=None)
    ap.add_argument("seed", type=int, nargs="?", default=None)
    ap.add_argument("--cek-loss", action="store_true",
                    help="uji 4 fungsi loss lalu keluar (tanpa GPU)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--root", default=os.environ.get(
        "SKRIPSI_ROOT", "/kaggle/working/SKRIPSI_LESI_KULIT"))
    ap.add_argument("--out", default=None, help="folder hasil (default results/Sx/seed_n)")
    ap.add_argument("--tag", default=None, help="tag cache (default: deteksi otomatis)")
    args = ap.parse_args(argv)

    if args.cek_loss:
        print("UJI LOSS (S2 CE, S3 CE+cw, S4 focal, S5 focal+cw) — label lunak")
        return cek_loss_semua()
    if args.skenario is None or args.seed is None:
        ap.error("skenario dan seed wajib (kecuali --cek-loss)")

    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("!! TIDAK ADA GPU — hentikan.", flush=True)
        return 2
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

    dir_cache = os.path.join(args.root, "cache")
    tag = args.tag or deteksi_tag(dir_cache)
    dir_out = args.out or os.path.join(args.root, "results", args.skenario,
                                       "seed_%d" % args.seed)

    try:
        jalankan(args.skenario, args.seed, args.epochs, dir_cache, dir_out, tag,
                 args.root)
    except Exception as e:                       # noqa: BLE001
        import traceback
        traceback.print_exc()
        os.makedirs(dir_out, exist_ok=True)
        try:
            tulis_json({"skenario": args.skenario, "seed": args.seed,
                        "gagal": True, "error": ("%s: %s"
                                                 % (type(e).__name__, str(e)))[:300]},
                       os.path.join(dir_out, "GAGAL.json"))
        except Exception:
            pass
        return 1
    finally:
        gc.collect()
    return 0

if __name__ == "__main__":
    sys.exit(main())