"""Đọc ảnh CÓ U từ file zip (BTXRD_v2), thu về IMG x IMG rồi lưu .npy để train nhanh.
Cách dùng: python du_lieu.py <file.zip> <thư mục ra> <IMG>"""
import json, os, re, sys, zipfile
import cv2
import numpy as np

zip_path, out, IMG = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)
# số ảnh (lành, ác) theo README_split.txt của BTXRD_v2, phần Split
CHUAN = {"train": (1068, 239), "val": (228, 52), "test": (229, 51)}

with zipfile.ZipFile(zip_path) as z:
    ten = z.namelist()

def tim(goc):
    kq = {}
    for n in ten:
        m = re.search(rf"(?:^|/){goc}/(train|val|test)/(images|masks?)/([^/]+)\.(?:png|jpe?g)$", n, re.I)
        if m:
            s, loai, stem = m.group(1).lower(), m.group(2).lower(), m.group(3)
            kq.setdefault(s, {}).setdefault("anh" if loai == "images" else "mask", {})[stem] = n
    return kq

nguon = "Split"
files = tim("Split")
if set(files) != {"train", "val", "test"}:
    nguon = "Split_full (chỉ lấy ảnh có u)"
    files = tim("Split_full")
if set(files) != {"train", "val", "test"}:
    sys.exit(f"DỪNG: không thấy Split/train, val, test trong {zip_path}.\nVài tên file trong zip: {ten[:8]}")
print("Nguồn:", nguon)

def doc(z, n, flag):
    a = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), flag)
    if a is None:
        sys.exit(f"DỪNG: không đọc được {n}")
    return a

def mot_anh(a):
    z, stem, f = a
    if stem not in f["mask"]:
        sys.exit(f"DỪNG: ảnh {stem} không có mask")
    goc = doc(z, f["mask"][stem], cv2.IMREAD_GRAYSCALE)
    if goc.max() == 0:
        return None
    la = set(np.unique(goc)) - {0, 128, 255}
    if la:
        sys.exit(f"DỪNG: mask {stem} có giá trị lạ {sorted(la)[:5]} (chỉ được 0, 128, 255)")
    x = doc(z, f["anh"][stem], cv2.IMREAD_COLOR)
    if x.shape[:2] != goc.shape:      # ảnh có thẻ xoay EXIF: thử đọc không xoay cho khớp mask
        x = doc(z, f["anh"][stem], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        lech.append(stem) if x.shape[:2] != goc.shape else None
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    x = cv2.resize(x, (IMG, IMG), interpolation=cv2.INTER_AREA)
    m = cv2.resize(goc, (IMG, IMG), interpolation=cv2.INTER_NEAREST_EXACT)
    cuu = m.max() == 0
    if cuu:   # u quá nhỏ, thu ảnh xong mất hẳn: giữ các điểm có chạm vào u
        m = np.where(cv2.resize((goc > 0).astype(np.float32), (IMG, IMG), interpolation=cv2.INTER_AREA) > 0, goc.max(), 0)
    y = np.zeros((IMG, IMG), np.uint8)
    y[m == 128], y[m == 255] = 1, 2
    return stem, x, y, cuu

tap, lech = {}, []
for s in ("train", "val", "test"):
    f = files[s]
    with zipfile.ZipFile(zip_path) as z:
        kq = [r for r in (mot_anh((z, st, f)) for st in sorted(f["anh"])) if r]
    tap[s] = [r[0] for r in kq]
    Y = np.stack([r[2] for r in kq])
    np.save(f"{out}/X_{s}.npy", np.stack([r[1] for r in kq])); np.save(f"{out}/Y_{s}.npy", Y)
    ac = int((Y == 2).any((1, 2)).sum()); lanh = len(Y) - ac
    print(f"  {s:<5}: {len(Y)} ảnh có u (lành {lanh}, ác {ac}) | u bị mất khi thu nhỏ, đã giữ lại: {sum(r[3] for r in kq)}")
    if (lanh, ac) != CHUAN[s]:
        sys.exit(f"DỪNG: tập {s} phải có {CHUAN[s][0]} ảnh lành và {CHUAN[s][1]} ảnh ác. File zip này không phải BTXRD_v2 đúng.")
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    trung = set(tap[a]) & set(tap[b])
    if trung:
        sys.exit(f"DỪNG: {len(trung)} ảnh nằm ở cả {a} và {b}")
if lech:
    print(f"CHÚ Ý: {len(lech)} ảnh có kích thước khác mask: {lech[:5]}")
json.dump(tap, open(f"{out}/ten_anh.json", "w"))
print("Không có ảnh trùng tên giữa train, val, test. Dữ liệu sẵn sàng.")
