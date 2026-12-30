"""Gộp mọi run đã xong thành bảng số liệu cho bài báo.
Cách dùng: python tong_hop.py <thư mục kết quả> <thư mục .npy của du_lieu.py>

Trước khi chấm, mọi vùng dự đoán nhỏ hơn PX_MIN = 5 điểm ảnh (liên thông 8) bị bỏ, như nhau cho mọi mô hình.
Lý do: 12 trong 21 mô hình gán nhãn u cho vài điểm ảnh lẻ ở đúng góc ảnh trên gần hết tập test, làm tỷ lệ bỏ sót
gần bằng 0 và HD95, ASSD tăng giả tạo. Bước này chấm lại từ mask_test.zip nên không phải train lại;
test_per_image.csv của từng run vẫn là điểm trước khi lọc.

Định nghĩa các chỉ số:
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

PX_MIN = 5

def bo_vun(p):
    """Bỏ các vùng dự đoán (gộp lành và ác, liên thông 8) có ít hơn PX_MIN điểm ảnh."""
    nh, n = ndimage.label(p > 0, np.ones((3, 3)))
    return np.where((np.bincount(nh.ravel()) < PX_MIN)[nh], 0, p) if n else p

def cham(d):
    """Điểm từng ảnh sau khi lọc, tính từ mask đã lưu (tính một lần rồi lưu lại)."""
    f = f"{d}/test_per_image_loc{PX_MIN}px.csv"
    if not os.path.exists(f):
        kq = []
        with zipfile.ZipFile(f"{d}/mask_test.zip") as z:
            for ten, y in zip(TEN, GT):
                m = cv2.imdecode(np.frombuffer(z.read(f"{ten}.png"), np.uint8), 0)
                m = bo_vun((m == 128) * np.uint8(1) + (m == 255) * np.uint8(2)); g, p = y > 0, m > 0
                r = {"image": ten, "gt_class": int(np.bincount(y[g], minlength=3)[1:].argmax() + 1),
                     "pred_class": int(np.bincount(m[p], minlength=3)[1:].argmax() + 1) if p.any() else 0,
                     "gt_px": int(g.sum()), "pred_px": int(p.sum()), "giao_px": int((g & p).sum())}
                r["dice_u"] = 2 * r["giao_px"] / (r["gt_px"] + r["pred_px"])
                r.update({"hd95": np.nan, "assd": np.nan, "bf1": 0.0})
                if p.any():
                    vg, vp = vien(g), vien(p)
                    d1 = ndimage.distance_transform_edt(~vg)[vp]; d2 = ndimage.distance_transform_edt(~vp)[vg]
                    r["hd95"] = float(np.percentile(np.hstack([d1, d2]), 95)); r["assd"] = (d1.sum() + d2.sum()) / (len(d1) + len(d2))
                    a, b = (d1 <= 2).mean(), (d2 <= 2).mean()
                    r["bf1"] = 2 * a * b / (a + b) if a + b else 0.0
                for c, k in ((1, "lanh"), (2, "ac")):
                    r[f"gt_{k}"], r[f"pred_{k}"], r[f"giao_{k}"] = int((y == c).sum()), int((m == c).sum()), int(((y == c) & (m == c)).sum())
                r["ket_luan"] = ("bo_sot" if r["pred_px"] == 0 else "sai_vi_tri" if r["giao_px"] == 0
                                 else "dung_loai" if r["pred_class"] == r["gt_class"] else "nham_loai")
                kq.append(r)
        pd.DataFrame(kq).to_csv(f, index=False)
    return pd.read_csv(f).set_index("image")

CH, D = {}, {}
for f in sorted(glob.glob(f"{goc}/runs/*/XONG")):
    d = os.path.dirname(f); c = json.load(open(f"{d}/cau_hinh.json"))
    CH[c["ten"], c["seed"]] = c
    D[c["ten"], c["seed"]] = cham(d)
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

# Bảng 1 của bài báo: trung bình ± độ lệch chuẩn giữa các seed
COT_BB = [("Dice B", "dice_lanh", 3), ("Dice M", "dice_ac", 3), ("Dice mac.", "dice_macro", 3), ("F1", "f1", 3), ("Prec.", "precision", 3),
          ("Rec.", "recall", 3), ("IoU", "iou", 3), ("BF1", "bf1", 3), ("HD95", "hd95_trung_vi", 1), ("ASSD", "assd", 1), ("Miss (%)", "bo_sot_%", 1)]
bb = []
for t in ten_co:
    x = b1[b1.mo_hinh == t]; r = {"Mô hình": t, "Số seed": len(x)}
    for nhan, c, n in COT_BB:
        r[nhan] = f"{x[c].mean():.{n}f}" + (f" ± {x[c].std():.{n}f}" if len(x) > 1 else "")
    r["Par. (M)"] = f"{x.trieu_tham_so.iloc[0]:.2f}"; bb.append(r)
bb = pd.DataFrame(bb)

# Bảng 2 của bài báo: kiểm định theo cặp trên cùng ảnh test, Dice từng ảnh lấy trung bình các seed. Bootstrap 5.000 lần theo ảnh
rng = np.random.default_rng(0); idx = rng.integers(0, len(anh), (5000, len(anh)))
COT = ["giao_lanh", "gt_lanh", "pred_lanh", "giao_ac", "gt_ac", "pred_ac"]

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); m = 0
    for r, j in enumerate(o):
        m = max(m, p[j] * (len(p) - r)); q[j] = min(m, 1)
    return q

def seed_co(n):
    return sorted(s for t, s in D if t == n)

def mac_bs(n, s):
    """Dice macro của một run trên từng lần bootstrap."""
    t = D[n, s][COT].values.astype(float)[idx].sum(1)
    return (2 * t[:, 0] / np.maximum(t[:, 1] + t[:, 2], 1) + 2 * t[:, 3] / np.maximum(t[:, 4] + t[:, 5], 1)) / 2

def so_sanh(a, b, bo_seed_b=None):
    """a trừ b. Mặc định chỉ dùng seed mà cả hai đều có; bo_seed_b: bỏ một seed của b, a vẫn đủ seed."""
    sa = sb = sorted(set(seed_co(a)) & set(seed_co(b)))
    if bo_seed_b is not None:
        sb = [s for s in sb if s != bo_seed_b]
    if not sa or not sb: return None
    hieu = np.mean([D[a, s].dice_u.values for s in sa], 0) - np.mean([D[b, s].dice_u.values for s in sb], 0)
    bs = hieu[idx].mean(1)
    bm = np.mean([mac_bs(a, s) for s in sa], 0) - np.mean([mac_bs(b, s) for s in sb], 0)
    ma, mb = [macro(D[a, s])[2] for s in sa], [macro(D[b, s])[2] for s in sb]
    return {"mo_hinh": a, "so_voi": b, "seed_mo_hinh": " ".join(map(str, sa)), "seed_so_voi": " ".join(map(str, sb)),
            "chenh_dice_tung_anh": hieu.mean(), "ci95_duoi": np.percentile(bs, 2.5), "ci95_tren": np.percentile(bs, 97.5),
            "p_wilcoxon": stats.wilcoxon(hieu).pvalue if np.any(hieu != 0) else 1.0,
            "chenh_dice_macro": np.mean(ma) - np.mean(mb), "macro_ci95_duoi": np.percentile(bm, 2.5), "macro_ci95_tren": np.percentile(bm, 97.5),
            "p_welch_giua_seed": stats.ttest_ind(ma, mb, equal_var=False).pvalue if min(len(ma), len(mb)) > 1 else np.nan}

def bang_ss(cap, **kw):
    k = pd.DataFrame([r for r in (so_sanh(*c, **kw) for c in cap) if r])
    if len(k):
        k.insert(list(k.columns).index("p_wilcoxon") + 1, "p_holm", holm(k.p_wilcoxon))
    return k

MOC = "khong_attention"
cap = [(t, MOC) for t in ten_co if t != MOC] if MOC in ten_co else []
b2 = bang_ss(cap)
# Độ bền: bỏ lần chạy U-Net có Dice macro thấp nhất (seed 42 trong bài báo)
b2c = pd.DataFrame()
if cap and len(seed_co(MOC)) > 1:
    b2c = bang_ss(cap, bo_seed_b=min(seed_co(MOC), key=lambda s: macro(D[MOC, s])[2]))
b2b = bang_ss([(f"{t}_skip", f"{t}_bottleneck") for t in ("nala", "loglinear", "multipole")])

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

# Bảng 4: có khoanh trúng u không, và gán đúng loại lành / ác không (loại chiếm nhiều điểm ảnh hơn trong vùng dự đoán)
b4 = []
for t in ten_co:
    x = pd.concat([v for (n, s), v in D.items() if n == t])
    for c, k in ((1, "lanh"), (2, "ac")):
        y = x[x.gt_class == c].ket_luan; trung = y.isin(["dung_loai", "nham_loai"]).sum()
        b4.append({"mo_hinh": t, "loai_that": k, **{f"{q}_%": 100 * (y == q).mean() for q in ("dung_loai", "nham_loai", "sai_vi_tri", "bo_sot")},
                   "nham_loai_khi_khoanh_trung_%": 100 * (y == "nham_loai").sum() / max(trung, 1)})
b4 = pd.DataFrame(b4)

bang = {"0_bang_bai_bao": bb, "1_ket_qua_tung_run": b1, "1b_trung_binh_seed": b1tb, "2_so_voi_khong_attention": b2,
        "2b_skip_so_voi_bottleneck": b2b, "2c_bo_seed_thap_nhat": b2c, "3_theo_nhom": b3, "4_loai_u": b4}
for f in glob.glob(f"{ra}/2b_bottleneck_so_voi_skip.csv"): os.remove(f)      # tên bảng của bản cũ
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
