"""Train 1 mô hình, chọn epoch tốt nhất trên VAL, chấm trên TEST.
Cách dùng: python train_eval.py --ten nala_skip --seed 42 --data <dir .npy> --ra <thư mục kết quả>"""
import argparse, csv, json, os, shutil, time, zipfile
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import cv2
import numpy as np
import tensorflow as tf
from scipy import ndimage
from mo_hinh import tao_mo_hinh

ap = argparse.ArgumentParser()
ap.add_argument("--ten"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--data"); ap.add_argument("--ra")
ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--patience", type=int, default=15)
ap.add_argument("--luu_trong_so", type=int, default=1); ap.add_argument("--thu", type=int, default=0)
a = ap.parse_args()

gpu = tf.config.list_physical_devices("GPU")
for g in gpu:
    tf.config.experimental.set_memory_growth(g, True)
tf.keras.utils.set_random_seed(a.seed)
AUTO = tf.data.AUTOTUNE
doc = lambda s: (np.load(f"{a.data}/X_{s}.npy"), np.load(f"{a.data}/Y_{s}.npy"))
TEN = json.load(open(f"{a.data}/ten_anh.json"))
chuan_hoa = lambda x: tf.cast(x, tf.float32) / 127.5 - 1.0     # [-1, 1], đúng như ResNet50V2 đã được pretrain


def tang_cuong(x, y):
    x, y = chuan_hoa(x), tf.one_hot(tf.cast(y, tf.int32), 3)
    if tf.random.uniform(()) > 0.5:
        x, y = tf.reverse(x, [1]), tf.reverse(y, [1])
    if tf.random.uniform(()) > 0.5:
        x, y = tf.reverse(x, [0]), tf.reverse(y, [0])
    return x + tf.random.uniform((), -0.1, 0.1), y              # = ±0,05 trên thang [0, 1]


TS_LOP = tf.constant([0.1, 0.4, 1.0])                           # nền, lành, ác

def ham_mat_mat(y, p):
    """Cross-entropy có trọng số + Dice có trọng số tính trên cả batch (giống bản tháng 7)."""
    y = tf.cast(y, tf.float32)
    p = tf.clip_by_value(tf.cast(p, tf.float32), 1e-7, 1 - 1e-7)
    ce = tf.reduce_mean(-tf.reduce_sum(y * tf.math.log(p), -1) * tf.reduce_sum(y * TS_LOP, -1))
    giao = tf.reduce_sum(y * p, [0, 1, 2])
    tong = tf.reduce_sum(y, [0, 1, 2]) + tf.reduce_sum(p, [0, 1, 2])
    dice = (2 * giao + 1e-5) / (tong + 1e-5)
    return ce + tf.reduce_sum((1 - dice) * TS_LOP) / tf.reduce_sum(TS_LOP)


model = tao_mo_hinh(a.ten, img=np.load(f"{a.data}/X_val.npy", mmap_mode="r").shape[1])
model.compile(tf.keras.optimizers.Adam(a.lr, clipnorm=1.0), ham_mat_mat, jit_compile=False)
so_tham_so = model.count_params()


@tf.function(reduce_retracing=True)
def suy_luan(x):
    return tf.cast(tf.argmax(model(chuan_hoa(x), training=False), -1), tf.uint8)

def du_doan(X):
    return np.concatenate([suy_luan(tf.constant(X[i:i + a.batch])).numpy() for i in range(0, len(X), a.batch)])

def dice_gop(Y, P):
    """Dice gộp toàn tập cho từng lớp: (lành, ác)."""
    d = []
    for c in (1, 2):
        t, p = Y == c, P == c
        d.append(2.0 * (t & p).sum() / max(t.sum() + p.sum(), 1))
    return d


Xtr, Ytr = doc("train")
buoc = len(Xtr) // a.batch
with tf.device("CPU:0"):
    Xt, Yt = tf.constant(Xtr), tf.constant(Ytr)
ds = (tf.data.Dataset.range(len(Xtr)).shuffle(len(Xtr), seed=a.seed, reshuffle_each_iteration=True)
      .map(lambda i: tang_cuong(tf.gather(Xt, i), tf.gather(Yt, i)), num_parallel_calls=AUTO)
      .batch(a.batch, drop_remainder=True).prefetch(AUTO))

# ---------------------------------------------------------------- chạy thử
if a.thu:
    it = iter(ds.repeat())
    for _ in range(3):
        l0 = float(model.train_on_batch(*next(it)))
    t = time.time()
    for _ in range(a.thu):
        loss = float(model.train_on_batch(*next(it)))
    s = (time.time() - t) / a.thu
    vram = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e9 if gpu else float("nan")
    assert np.isfinite([l0, loss]).all(), "Loss bị NaN"
    print("THU " + json.dumps({"ten": a.ten, "trieu_tham_so": so_tham_so / 1e6, "giay_moi_epoch": s * buoc,
                               "vram_GB": vram, "loss": loss}))
    raise SystemExit

# ---------------------------------------------------------------- train
tam = f"/content/tam/{a.ten}_s{a.seed}"
shutil.rmtree(tam, ignore_errors=True); os.makedirs(tam)
Xv, Yv = doc("val")
tot = {"macro": -1.0, "epoch": 0, "w": None}
cho_dung = cho_giam = 0
t0 = time.time()
log = open(f"{tam}/training_log.csv", "w", newline="")
ghi = csv.writer(log)
ghi.writerow(["epoch", "loss", "val_dice_lanh", "val_dice_ac", "val_dice_macro", "lr", "giay"])
for ep in range(1, a.epochs + 1):
    te = time.time()
    loss = float(model.fit(ds, epochs=1, verbose=0, shuffle=False).history["loss"][0])
    if not np.isfinite(loss):
        raise SystemExit("DỪNG: loss bị NaN")
    dl, da = dice_gop(Yv, du_doan(Xv))
    macro = (dl + da) / 2
    lr = float(model.optimizer.learning_rate)
    dau = ""
    if macro > tot["macro"] + 1e-4:
        tot = {"macro": macro, "epoch": ep, "w": model.get_weights()}
        cho_dung = cho_giam = 0; dau = " *"
    else:
        cho_dung += 1; cho_giam += 1
        if cho_giam >= 6 and lr > 1e-6:
            model.optimizer.learning_rate.assign(max(lr * 0.5, 1e-6)); cho_giam = 0
    ghi.writerow([ep, loss, dl, da, macro, lr, round(time.time() - te, 1)]); log.flush()
    print(f"epoch {ep:3d} | loss {loss:.4f} | val Dice lành {dl:.4f} ác {da:.4f} macro {macro:.4f} | "
          f"lr {lr:.1e} | {time.time() - te:.0f}s{dau}", flush=True)
    if cho_dung >= a.patience:
        print(f"Dừng sớm: {a.patience} epoch không tăng."); break
log.close()
phut = (time.time() - t0) / 60
model.set_weights(tot["w"])
print(f"Dùng epoch {tot['epoch']} (val macro {tot['macro']:.4f}), train {phut:.0f} phút")

# ---------------------------------------------------------------- chấm TEST
CHEO = ndimage.generate_binary_structure(2, 1)

def hd95(p, g):
    """HD95 đối xứng, đơn vị pixel của ảnh đã thu nhỏ. Rỗng nếu một trong hai mask rỗng."""
    if not p.any() or not g.any():
        return ""
    vp, vg = p & ~ndimage.binary_erosion(p, CHEO), g & ~ndimage.binary_erosion(g, CHEO)
    d1 = ndimage.distance_transform_edt(~vg)[vp]; d2 = ndimage.distance_transform_edt(~vp)[vg]
    return float(np.percentile(np.hstack([d1, d2]), 95))

X, Y = doc("test")
P = du_doan(X)
hang = []
with zipfile.ZipFile(f"{tam}/mask_test.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for ten, g, p in zip(TEN["test"], Y, P):
        G, Q = g > 0, p > 0
        r = {"image": ten, "gt_class": int(np.bincount(g[G], minlength=3)[1:].argmax() + 1),
             "pred_class": int(np.bincount(p[Q], minlength=3)[1:].argmax() + 1) if Q.any() else 0,
             "gt_px": int(G.sum()), "pred_px": int(Q.sum()), "giao_px": int((G & Q).sum())}
        r["dice_u"] = 2 * r["giao_px"] / (r["gt_px"] + r["pred_px"])
        r["hd95"] = hd95(Q, G)
        for c, k in ((1, "lanh"), (2, "ac")):
            r[f"gt_{k}"], r[f"pred_{k}"] = int((g == c).sum()), int((p == c).sum())
            r[f"giao_{k}"] = int(((g == c) & (p == c)).sum())
        hang.append(r)
        z.writestr(f"{ten}.png", cv2.imencode(".png", np.array([0, 128, 255], np.uint8)[p])[1].tobytes())
with open(f"{tam}/test_per_image.csv", "w", newline="") as f:
    w = csv.DictWriter(f, hang[0].keys()); w.writeheader(); w.writerows(hang)
if a.luu_trong_so:
    gon = tao_mo_hinh(a.ten, img=X.shape[1], weights=None)     # model chưa compile nên file không kèm trạng thái Adam (nhẹ hơn 3 lần)
    gon.set_weights(tot["w"])
    gon.save_weights(f"{tam}/trong_so.weights.h5")
dl, da = dice_gop(Y, P)
json.dump({"ten": a.ten, "seed": a.seed, "lr": a.lr, "batch": a.batch, "epochs_toi_da": a.epochs, "patience": a.patience,
           "img": int(X.shape[1]), "epoch_tot_nhat": tot["epoch"], "so_epoch_da_chay": ep, "val_dice_macro": tot["macro"],
           "phut_train": phut, "trieu_tham_so": so_tham_so / 1e6, "tensorflow": tf.__version__,
           "gpu": tf.config.experimental.get_device_details(gpu[0]).get("device_name", "") if gpu else "CPU",
           "test_dice_macro": (dl + da) / 2}, open(f"{tam}/cau_hinh.json", "w"), ensure_ascii=False, indent=1)
print(f"TEST: Dice lành {dl:.4f} | ác {da:.4f} | macro {(dl + da) / 2:.4f} | "
      f"trung bình từng ảnh {np.mean([r['dice_u'] for r in hang]):.4f} | bỏ sót {sum(r['pred_px'] == 0 for r in hang)}/{len(hang)}")

# chép sang Drive, tạo file XONG sau cùng để lần sau biết là đã đủ
os.makedirs(a.ra, exist_ok=True)
for f in os.listdir(tam):
    shutil.copy(f"{tam}/{f}", f"{a.ra}/{f}")
open(f"{a.ra}/XONG", "w").write("ok")
shutil.rmtree(tam)
