"""Gộp mọi run đã xong thành bảng số liệu cho bài báo.
Cách dùng: python tong_hop.py <thư mục kết quả> <thư mục .npy của du_lieu.py>

Bảng chính dùng đúng định nghĩa của bảng kết quả bài RGF:
  F1, Precision, Recall, IoU: gộp TP/FP/FN của cả hai lớp u, đoán đúng loại mới tính TP
  HD95 (trung vị) và ASSD (trung bình): vùng u nhị phân, trên các ảnh mô hình có khoanh
  BF1: F1 của viền, dung sai 2 pixel, trung bình trên mọi ảnh (bỏ sót tính 0)
"""
import glob, json, os, sys, zipfile
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage, stats

goc, data = sys.argv[1], sys.argv[2]
ra = f"{goc}/bang_so_lieu"; os.makedirs(ra, exist_ok=True)
THU_TU = ["khong_attention", "nala_bottleneck", "nala_skip", "loglinear_bottleneck", "loglinear_skip",
          "multipole_bottleneck", "multipole_skip"]
TEN = json.load(open(f"{data}/ten_anh.json"))["test"]
GT = np.load(f"{data}/Y_test.npy")
if not os.path.exists(f"{goc}/nhan_test.npz"):
    np.savez_compressed(f"{goc}/nhan_test.npz", y=GT, ten=np.array(TEN))
CHEO = ndimage.generate_binary_structure(2, 1)

def vien(m):
    return m & ~ndimage.binary_erosion(m, CHEO)

def hinh_hoc(d):
    """ASSD và BF1 từng ảnh, tính từ mask đã lưu (tính một lần rồi lưu lại)."""
    f = f"{d}/hinh_hoc.csv"
    if not os.path.exists(f):
        kq = []
        with zipfile.ZipFile(f"{d}/mask_test.zip") as z:
            for ten, y in zip(TEN, GT):
                g, p = y > 0, cv2.imdecode(np.frombuffer(z.read(f"{ten}.png"), np.uint8), 0) > 0
                assd, bf1 = np.nan, 0.0
                if p.any():
                    vg, vp = vien(g), vien(p)
                    d1 = ndimage.distance_transform_edt(~vg)[vp]; d2 = ndimage.distance_transform_edt(~vp)[vg]
                    assd = (d1.sum() + d2.sum()) / (len(d1) + len(d2))
                    a, b = (d1 <= 2).mean(), (d2 <= 2).mean()
                    bf1 = 2 * a * b / (a + b) if a + b else 0.0
                kq.append((ten, assd, bf1))
        pd.DataFrame(kq, columns=["image", "assd", "bf1"]).to_csv(f, index=False)
    return pd.read_csv(f).set_index("image")

CH, D = {}, {}
for f in sorted(glob.glob(f"{goc}/runs/*/XONG")):
    d = os.path.dirname(f); c = json.load(open(f"{d}/cau_hinh.json"))
    CH[c["ten"], c["seed"]] = c
    D[c["ten"], c["seed"]] = pd.read_csv(f"{d}/test_per_image.csv").set_index("image").join(hinh_hoc(d))
if not D:
    sys.exit("Chưa có run nào xong.")
ten_co = [t for t in THU_TU if any(k[0] == t for k in D)]
anh = next(iter(D.values())).index
for k, v in D.items():
    if not v.index.equals(anh):
        sys.exit(f"DỪNG: {k} chấm trên tập ảnh khác")

khac = {tuple(c[k] for k in ("lr", "batch", "epochs_toi_da", "patience", "img")) for c in CH.values()}
if len(khac) > 1:
    print("CẢNH BÁO: các run dùng cấu hình khác nhau, không nên đặt chung một bảng:", khac)

def macro(x):
    """Dice gộp (lành, ác, macro). x: bảng từng ảnh."""
    r = [2 * x[f"giao_{k}"].sum() / max(x[f"gt_{k}"].sum() + x[f"pred_{k}"].sum(), 1) for k in ("lanh", "ac")]
    return r[0], r[1], sum(r) / 2

# Bảng 1: mỗi dòng 1 run
b1 = []
for t in ten_co:
    for (n, s), x in D.items():
        if n != t: continue
        l, a, m = macro(x); g, p, i = x.gt_px.sum(), x.pred_px.sum(), x.giao_px.sum(); co = x[x.pred_px > 0]
        tp = x.giao_lanh.sum() + x.giao_ac.sum()
        fp, fn = x.pred_lanh.sum() + x.pred_ac.sum() - tp, x.gt_lanh.sum() + x.gt_ac.sum() - tp
        b1.append({"mo_hinh": n, "seed": s, "trieu_tham_so": CH[n, s]["trieu_tham_so"],
                   "dice_lanh": l, "dice_ac": a, "dice_macro": m,
                   "f1": 2 * tp / (2 * tp + fp + fn), "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn), "iou": tp / (tp + fp + fn),
                   "bf1": x.bf1.mean(), "assd": x.assd.mean(), "bo_sot_%": 100 * (x.pred_px == 0).mean(),
                   "dice_u_tung_anh": x.dice_u.mean(), "dice_u_trung_vi": x.dice_u.median(),
                   "iou_vung_u": i / (g + p - i), "precision_vung_u": i / max(p, 1), "recall_vung_u": i / g,
                   "hd95_trung_binh": x.hd95.mean(), "hd95_trung_vi": x.hd95.median(), "so_anh_tinh_hd95": int(x.hd95.notna().sum()),
                   "bo_sot": int((x.pred_px == 0).sum()), "so_anh": len(x),
                   "dung_loai_khi_phat_hien": float((co.pred_class == co.gt_class).mean()),
                   "epoch_tot_nhat": CH[n, s]["epoch_tot_nhat"], "val_dice_macro": CH[n, s]["val_dice_macro"],
                   "phut_train": CH[n, s]["phut_train"]})
b1 = pd.DataFrame(b1)
so = ["dice_lanh", "dice_ac", "dice_macro", "f1", "precision", "recall", "iou", "bf1", "hd95_trung_vi", "assd", "bo_sot_%",
      "dice_u_tung_anh"]
b1tb = b1.groupby("mo_hinh")[so].agg(["mean", "std"]).reindex(ten_co)
b1tb.columns = ["_".join(c) for c in b1tb.columns]
b1tb.insert(0, "so_seed", b1.groupby("mo_hinh").size().reindex(ten_co)); b1tb = b1tb.reset_index()

# Bảng chính của bài báo: cùng cột với bảng RGF, trung bình ± độ lệch chuẩn giữa các seed
COT_BB = [("Dice B", "dice_lanh", 3), ("Dice M", "dice_ac", 3), ("Dice mac.", "dice_macro", 3), ("F1", "f1", 3), ("Prec.", "precision", 3),
          ("Rec.", "recall", 3), ("IoU", "iou", 3), ("BF1", "bf1", 3), ("HD95", "hd95_trung_vi", 1), ("ASSD", "assd", 1), ("Miss (%)", "bo_sot_%", 1)]
bb = []
for t in ten_co:
    x = b1[b1.mo_hinh == t]; r = {"Mô hình": t, "Số seed": len(x)}
    for nhan, c, n in COT_BB:
        r[nhan] = f"{x[c].mean():.{n}f}" + (f" ± {x[c].std():.{n}f}" if len(x) > 1 else "")
    r["Par. (M)"] = f"{x.trieu_tham_so.iloc[0]:.2f}"; bb.append(r)
bb = pd.DataFrame(bb)

# Bảng 2: kiểm định theo cặp trên cùng ảnh test. Chỉ so các seed mà cả hai mô hình đều có
rng = np.random.default_rng(0); idx = rng.integers(0, len(anh), (2000, len(anh)))
COT = ["giao_lanh", "gt_lanh", "pred_lanh", "giao_ac", "gt_ac", "pred_ac"]

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); m = 0
    for r, j in enumerate(o):
        m = max(m, p[j] * (len(p) - r)); q[j] = min(m, 1)
    return q

def so_sanh(a, b):
    """a trừ b."""
    ss = sorted({s for n, s in D if n == a} & {s for n, s in D if n == b})
    if not ss: return None
    da = np.mean([D[a, s].dice_u.values for s in ss], 0); db = np.mean([D[b, s].dice_u.values for s in ss], 0)
    hieu = da - db
    p = stats.wilcoxon(hieu).pvalue if np.any(hieu != 0) else 1.0
    bs = hieu[idx].mean(1)
    def mac(n):
        kq = []
        for s in ss:
            v = D[n, s][COT].values.astype(float); t = v[idx].sum(1)
            kq.append((2 * t[:, 0] / np.maximum(t[:, 1] + t[:, 2], 1) + 2 * t[:, 3] / np.maximum(t[:, 4] + t[:, 5], 1)) / 2)
        return np.mean(kq, 0)
    bm = mac(a) - mac(b)
    dm = np.mean([macro(D[a, s])[2] - macro(D[b, s])[2] for s in ss])
    r = {"mo_hinh": a, "so_voi": b, "so_seed": len(ss), "chenh_dice_tung_anh": hieu.mean(),
         "ci95_duoi": np.percentile(bs, 2.5), "ci95_tren": np.percentile(bs, 97.5), "p_wilcoxon": p,
         "chenh_dice_macro": dm, "macro_ci95_duoi": np.percentile(bm, 2.5), "macro_ci95_tren": np.percentile(bm, 97.5)}
    s = ss[0]; ma, mb = D[a, s].pred_px.values == 0, D[b, s].pred_px.values == 0
    n10, n01 = int((ma & ~mb).sum()), int((~ma & mb).sum())
    r.update({"seed_mcnemar": s, "chi_a_bo_sot": n10, "chi_b_bo_sot": n01,
              "p_mcnemar": stats.binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0})
    return r

def bang_ss(cap):
    k = [r for r in (so_sanh(*c) for c in cap) if r]
    k = pd.DataFrame(k)
    if len(k):
        k["p_holm_wilcoxon"] = holm(k.p_wilcoxon); k["p_holm_mcnemar"] = holm(k.p_mcnemar)
    return k

b2 = bang_ss([(t, "khong_attention") for t in ten_co if t != "khong_attention"])
b2b = bang_ss([(f"{t}_bottleneck", f"{t}_skip") for t in ("nala", "loglinear", "multipole")])

# Bảng 3: theo kích thước u (chia 3 nhóm bằng nhau) và loại u
g = next(iter(D.values()))
nhom = pd.qcut(g.gt_px.rank(method="first"), 3, labels=["nho", "vua", "lon"])
b3 = []
for t in ten_co:
    x = pd.concat([v for (n, s), v in D.items() if n == t])
    for ten_n, chon in [(f"u_{k}", nhom.index[nhom == k]) for k in ("nho", "vua", "lon")] + \
                       [("lanh", g.index[g.gt_class == 1]), ("ac", g.index[g.gt_class == 2])]:
        y = x[x.index.isin(chon)]
        b3.append({"mo_hinh": t, "nhom": ten_n, "so_anh": len(chon), "gt_px_nho_nhat": int(g.loc[chon].gt_px.min()),
                   "gt_px_lon_nhat": int(g.loc[chon].gt_px.max()), "dice_u_tung_anh": y.dice_u.mean(),
                   "ti_le_bo_sot": float((y.pred_px == 0).mean())})
b3 = pd.DataFrame(b3)

bang = {"0_bang_bai_bao": bb, "1_ket_qua_tung_run": b1, "1b_trung_binh_seed": b1tb, "2_so_voi_khong_attention": b2,
        "2b_bottleneck_so_voi_skip": b2b, "3_theo_nhom": b3}
with pd.ExcelWriter(f"{ra}/so_lieu_bai_bao.xlsx") as w:
    for k, v in bang.items():
        v.to_excel(w, sheet_name=k, index=False)
        v.to_csv(f"{ra}/{k}.csv", index=False, encoding="utf-8-sig")
        for i, c in enumerate(v.columns):
            w.sheets[k].column_dimensions[w.sheets[k].cell(1, i + 1).column_letter].width = max(12, len(str(c)) + 2)
with zipfile.ZipFile(f"{goc}/gui_claude.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(f"{ra}/*") + [f"{goc}/nhan_test.npz"] + [f for f in glob.glob(f"{goc}/runs/*/*") if not f.endswith(".h5")]:
        z.write(f, os.path.relpath(f, goc))
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
print(bb.to_string(index=False))
thieu = [t for t in THU_TU if t not in ten_co]
print("\nCòn thiếu:", ", ".join(thieu) if thieu else "không, đủ 7 mô hình")
print("Đã lưu:", f"{ra}/so_lieu_bai_bao.xlsx", "và", f"{goc}/gui_claude.zip")
