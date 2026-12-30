"""Tạo lại notebook vẽ dự đoán của 280 ảnh kiểm tra. Chạy: python build_notebook_test.py"""
import json, os
GOC = os.path.dirname(os.path.abspath(__file__))
MH = open(os.path.join(GOC, "tools", "mo_hinh.py"), encoding="utf8").read()
c=[]
md=lambda s:c.append(("markdown",s.strip("\n"))); code=lambda s:c.append(("code",s.strip("\n")))
md('''
# Test 280 ảnh qua 7 mô hình × 3 seed: ảnh gốc, mask thật, ảnh dự đoán, Dice

**Cách chạy:** Runtime → **Run all**, bấm cho phép vào Drive. Không cần GPU, mất vài phút.

Mặc định notebook dùng mask dự đoán mà lần train trước đã lưu trên Drive (cùng mô hình, cùng 280 ảnh kiểm tra), nên không phải chạy lại mô hình. Muốn nạp trọng số và dự đoán lại từ đầu thì đặt `CHAY_LAI_MO_HINH = True` và bật GPU.

Kết quả nằm trong `MyDrive/HoiNghi_NCT2027_test_anh/`:
- `anh/u_lanh/`, `anh/u_ac/`: mỗi ảnh kiểm tra một file. Tên file bắt đầu bằng Dice đúng loại trung bình của 21 mô hình, nên xếp theo tên là xếp từ kém đến tốt
- `dice_tung_anh.xlsx`: Dice của từng ảnh, từng mô hình, từng seed
- `hinh5.png`: hình đen trắng cho bài báo, chọn ảnh ở mục 6
- `ket_qua_test_280_anh.zip`: gói tất cả, tự tải về máy
''')
md("## 1. Cấu hình")
code('''
from google.colab import drive, files
drive.mount("/content/drive")

DATA_ZIP = "/content/drive/MyDrive/BTXRD_v2.zip"                 # file zip dữ liệu, như lúc train
KET_QUA  = "/content/drive/MyDrive/HoiNghi_NCT2027_attention"    # thư mục kết quả của lần train
RA       = "/content/drive/MyDrive/HoiNghi_NCT2027_test_anh"     # thư mục riêng cho lần test này

SEEDS = [42, 43, 44]
CHAY_LAI_MO_HINH = False    # True: nạp trọng số, dự đoán lại (cần GPU)
TU_TAI_VE = True            # xong thì tự tải file zip về máy

MO_HINH = ["khong_attention", "nala_bottleneck", "nala_skip", "loglinear_bottleneck", "loglinear_skip",
           "multipole_bottleneck", "multipole_skip"]
TEN_HIEN = {"khong_attention": "U-Net", "nala_bottleneck": "NaLaFormer\\nbottleneck", "nala_skip": "NaLaFormer\\nskip",
            "loglinear_bottleneck": "Log-Linear\\nbottleneck", "loglinear_skip": "Log-Linear\\nskip",
            "multipole_bottleneck": "Multipole\\nbottleneck", "multipole_skip": "Multipole\\nskip"}
IMG = 320
''')
md("## 2. Đọc ảnh gốc và mask thật của 280 ảnh kiểm tra")
code('''
import glob, os, re, shutil, zipfile
import cv2, numpy as np, pandas as pd
from scipy import ndimage

if not os.path.exists(DATA_ZIP):
    thay = [p for k in range(1, 5) for p in glob.glob("/content/drive/MyDrive/" + "*/" * (k - 1) + "*BTXRD*.zip")]
    dung = [p for p in thay if os.path.basename(p) == os.path.basename(DATA_ZIP)]
    assert dung, f"Không thấy {DATA_ZIP}. Các file zip có tên BTXRD trên Drive: {thay}. Sửa DATA_ZIP ở mục 1."
    DATA_ZIP = dung[0]

def giai(z, n, co):
    return cv2.imdecode(np.frombuffer(z.read(n), np.uint8), co)

GOC, NHAN_GOC, NHAN, X = {}, {}, {}, {}      # ảnh xám gốc, mask gốc, mask 320 x 320, ảnh màu 320 x 320
with zipfile.ZipFile(DATA_ZIP) as z:
    f = {"images": {}, "masks": {}}
    for n in z.namelist():
        m = re.search(r"(?:^|/)Split/test/(images|masks?)/([^/]+)\\.(?:png|jpe?g)$", n, re.I)
        if m: f["images" if m[1].lower() == "images" else "masks"][m[2]] = n
    for ten in sorted(f["images"]):
        g = giai(z, f["masks"][ten], cv2.IMREAD_GRAYSCALE)
        a = giai(z, f["images"][ten], cv2.IMREAD_COLOR)
        if a.shape[:2] != g.shape:           # ảnh có thẻ xoay EXIF
            a = giai(z, f["images"][ten], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        m = cv2.resize(g, (IMG, IMG), interpolation=cv2.INTER_NEAREST_EXACT)
        if m.max() == 0:                     # u quá nhỏ, thu ảnh xong mất hẳn: giữ các điểm có chạm vào u
            m = np.where(cv2.resize((g > 0).astype(np.float32), (IMG, IMG), interpolation=cv2.INTER_AREA) > 0, g.max(), 0)
        GOC[ten], NHAN_GOC[ten] = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (g == 128) * np.uint8(1) + (g == 255) * np.uint8(2)
        NHAN[ten] = (m == 128) * np.uint8(1) + (m == 255) * np.uint8(2)
        X[ten] = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2RGB), (IMG, IMG), interpolation=cv2.INTER_AREA)
ANH = list(NHAN); LOAI = {t: int(NHAN[t].max()) for t in ANH}    # 1 = lành, 2 = ác
so = (sum(v == 1 for v in LOAI.values()), sum(v == 2 for v in LOAI.values()))
print(f"{len(ANH)} ảnh kiểm tra: {so[0]} u lành, {so[1]} u ác")
assert so == (229, 51), "Phải là 229 u lành và 51 u ác. File zip này không phải BTXRD_v2 đã dùng để train."
''')
md('''
## 3. Lấy dự đoán của 21 mô hình

Cell đầu chỉ ghi code mô hình ra máy Colab, dùng khi `CHAY_LAI_MO_HINH = True`.
''')
code("%%writefile /content/mo_hinh.py\n"+MH)
code('''
def tu_drive(d):
    """Mask dự đoán đã lưu lúc train (0 / 128 / 255) -> 0 / 1 / 2."""
    with zipfile.ZipFile(f"{d}/mask_test.zip") as z:
        p = np.stack([giai(z, f"{t}.png", cv2.IMREAD_GRAYSCALE) for t in ANH])
    return (p == 128) * np.uint8(1) + (p == 255) * np.uint8(2)

def chay_lai(d, ten):
    import sys, tensorflow as tf
    if "/content" not in sys.path: sys.path.insert(0, "/content")
    from mo_hinh import tao_mo_hinh
    tf.keras.backend.clear_session()
    m = tao_mo_hinh(ten, img=IMG, weights=None); m.load_weights(f"{d}/trong_so.weights.h5")
    x = np.stack([X[t] for t in ANH]).astype(np.float32) / 127.5 - 1.0
    return np.concatenate([np.argmax(m(x[i:i + 16], training=False).numpy(), -1) for i in range(0, len(x), 16)]).astype(np.uint8)

def bo_vun(p):
    """Bỏ vùng dưới 5 điểm ảnh, đúng như trong bài báo (lỗi điểm lẻ ở góc ảnh)."""
    nh, n = ndimage.label(p > 0, np.ones((3, 3)))
    return np.where((np.bincount(nh.ravel()) < 5)[nh], 0, p) if n else p

if CHAY_LAI_MO_HINH:
    import tensorflow as tf
    assert tf.config.list_physical_devices("GPU"), "Chưa bật GPU: Runtime → Change runtime type → chọn GPU, rồi Run all lại"
DU_DOAN, thieu = {}, []
for t in MO_HINH:
    for s in SEEDS:
        d = f"{KET_QUA}/runs/{t}_s{s}"; can = "trong_so.weights.h5" if CHAY_LAI_MO_HINH else "mask_test.zip"
        if not os.path.exists(f"{d}/{can}"):
            thieu.append(f"{t}_s{s}/{can}"); continue
        p = chay_lai(d, t) if CHAY_LAI_MO_HINH else tu_drive(d)
        if CHAY_LAI_MO_HINH and os.path.exists(f"{d}/mask_test.zip"):
            print(f"{t}_s{s}: khác mask đã lưu {100 * (p != tu_drive(d)).mean():.4f} % điểm ảnh")
        DU_DOAN[t, s] = dict(zip(ANH, map(bo_vun, p)))
assert not thieu, f"Thiếu file trong {KET_QUA}/runs: {thieu}"
print("Đủ dự đoán của", len(DU_DOAN), "mô hình")
''')
md('''
## 4. Dice từng ảnh

- **Dice**: chỉ so vị trí khối u, không xét lành hay ác.
- **Dice đúng loại**: điểm ảnh phải đúng cả vị trí lẫn loại u mới được tính là trùng.
- **Kết luận**: `bỏ sót` (không khoanh vùng nào), `sai vị trí` (có khoanh nhưng không chạm khối u), `nhầm loại` (chạm khối u, nhưng loại chiếm nhiều điểm ảnh hơn trong vùng dự đoán khác với nhãn) hoặc `đúng loại`.
''')
code('''
LOP = {0: "không có", 1: "lành", 2: "ác"}
hang = []
for (t, s), P in DU_DOAN.items():
    for ten in ANH:
        g, p = NHAN[ten], P[ten]; a, b, tr = int((g > 0).sum()), int((p > 0).sum()), int(((g > 0) & (p > 0)).sum())
        lp = 0 if b == 0 else (1 if (p == 1).sum() >= (p == 2).sum() else 2)
        hang.append({"anh": ten, "loai_that": LOP[LOAI[ten]], "mo_hinh": t, "seed": s, "u_px": a, "du_doan_px": b, "loai_du_doan": LOP[lp],
                     "dice": 2 * tr / (a + b), "dice_dung_loai": 2 * int(((g > 0) & (g == p)).sum()) / (a + b),
                     "ket_luan": "bỏ sót" if b == 0 else "sai vị trí" if tr == 0 else "đúng loại" if lp == LOAI[ten] else "nhầm loại"})
BANG = pd.DataFrame(hang)
TRA = {(r.anh, r.mo_hinh, r.seed): r for r in BANG.itertuples()}

tom = BANG.groupby("mo_hinh")[["dice", "dice_dung_loai"]].mean()
for k in ("đúng loại", "nhầm loại", "sai vị trí", "bỏ sót"):
    for l in ("lành", "ác"):
        x = BANG[BANG.loai_that == l]; tom[f"{k}, u {l} (%)"] = 100 * (x.ket_luan == k).groupby(x.mo_hinh).mean()
tom = tom.loc[MO_HINH]; display(tom.round(3))

rong = BANG.pivot_table(index=["anh", "loai_that", "u_px"], columns=["mo_hinh", "seed"], values="dice_dung_loai")[MO_HINH]
rong.columns = [f"{t}_s{s}" for t, s in rong.columns]; rong.insert(0, "trung_binh", rong.mean(axis=1))
TB = rong["trung_binh"].reset_index().set_index("anh")["trung_binh"]
TAM = "/content/test_anh"; shutil.rmtree(TAM, ignore_errors=True); os.makedirs(TAM)
with pd.ExcelWriter(f"{TAM}/dice_tung_anh.xlsx") as w:
    tom.round(4).to_excel(w, sheet_name="tom_tat")
    rong.round(3).sort_values("trung_binh", ascending=False).reset_index().to_excel(w, sheet_name="dice_dung_loai", index=False, freeze_panes=(1, 1))
    BANG.round(4).to_excel(w, sheet_name="chi_tiet", index=False, freeze_panes=(1, 1))
''')
md('''
## 5. Vẽ 280 ảnh

Mỗi file có ảnh gốc, mask thật và dự đoán của 7 mô hình ở từng seed. **Xanh: u lành. Cam: u ác. Đường trắng: viền của mask thật.** Khung trắng trên ảnh gốc là vùng được phóng to ở các ô dự đoán; vùng này chứa hết khối u và mọi vùng dự đoán.
''')
code('''
import matplotlib
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm
FONT = os.path.join(matplotlib.get_data_path(), "fonts/ttf/")
chu = lambda c, dam=False: ImageFont.truetype(FONT + ("DejaVuSans-Bold.ttf" if dam else "DejaVuSans.ttf"), c)
MAU = {1: (60, 140, 255), 2: (255, 140, 0)}
so_vn = lambda v: f"{v:.2f}".replace(".", ",")

def khung(ten, ds):
    """Khung cắt (x0, y0, x1, y1) theo tỷ lệ 0-1, chứa mask thật và mọi vùng dự đoán trong ds."""
    m = np.any([NHAN[ten] > 0] + [p > 0 for p in ds], 0); y, x = np.where(m)
    x0, x1, y0, y1 = x.min() / IMG, (x.max() + 1) / IMG, y.min() / IMG, (y.max() + 1) / IMG
    h, w = GOC[ten].shape
    canh = min(max((x1 - x0) * w, (y1 - y0) * h) * 1.35, max(w, h)); canh = max(canh, 0.3 * min(w, h))    # cạnh ô vuông, theo điểm ảnh gốc
    def doan(a, b, n):
        d = min(canh / n, 1.0); c = min(max((a + b) / 2 - d / 2, 0), 1 - d); return c, c + d
    (x0, x1), (y0, y1) = doan(x0, x1, w), doan(y0, y1, h)
    return x0, y0, x1, y1

def o_anh(ten, m, k, cao, rong, vien=True):
    """Ảnh X-quang trong khung k, tô vùng m (0/1/2), kẻ viền mask thật, đặt giữa ô rong x cao."""
    a = GOC[ten]; h, w = a.shape; x0, y0, x1, y1 = int(k[0] * w), int(k[1] * h), int(np.ceil(k[2] * w)), int(np.ceil(k[3] * h))
    tl = min(rong / (x1 - x0), cao / (y1 - y0)); W, H = max(1, round((x1 - x0) * tl)), max(1, round((y1 - y0) * tl))
    thu = lambda t, i: cv2.resize(t[y0:y1, x0:x1], (W, H), interpolation=i)
    im = np.repeat(thu(a, cv2.INTER_AREA if tl < 1 else cv2.INTER_LINEAR)[..., None], 3, 2).astype(np.float32)
    if m is not None:
        if m.shape != a.shape: m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        q = thu(m, cv2.INTER_NEAREST)
        for c, mau in MAU.items(): im[q == c] = 0.45 * im[q == c] + 0.55 * np.array(mau, np.float32)
    im = im.astype(np.uint8).copy()
    if vien:
        cs, _ = cv2.findContours((thu(NHAN_GOC[ten], cv2.INTER_NEAREST) > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (255, 255, 255), 1, cv2.LINE_AA)
    o = Image.new("RGB", (rong, cao), (0, 0, 0)); o.paste(Image.fromarray(im), ((rong - W) // 2, (cao - H) // 2))
    return o, ((rong - W) // 2, (cao - H) // 2, W, H)

def ve_mot_anh(ten):
    O, CT, KC, TREN, TRAI = 210, 40, 8, 100, 400
    n = len(SEEDS); cao = TREN + n * (O + CT + KC); T = Image.new("RGB", (TRAI + 60 + len(MO_HINH) * (O + KC), cao + 10), "white"); d = ImageDraw.Draw(T)
    d.text((12, 10), f"{ten}   |   mask thật: u {LOP[LOAI[ten]].upper()}, {int((NHAN[ten] > 0).sum())} điểm ảnh   |   Dice đúng loại trung bình: {so_vn(TB[ten])}", font=chu(20, True), fill="black")
    k = khung(ten, [P[ten] for P in DU_DOAN.values()]); lon = (cao - TREN - 60) // 2
    for j, (ten_o, m) in enumerate((("Ảnh gốc", None), ("Mask thật", NHAN_GOC[ten]))):
        o, (a, b, W, H) = o_anh(ten, m, (0, 0, 1, 1), lon, TRAI - 20, vien=False); y = 74 + j * (lon + 34)
        if j == 0: ImageDraw.Draw(o).rectangle((a + k[0] * W, b + k[1] * H, a + k[2] * W - 1, b + k[3] * H - 1), outline="white", width=2)
        d.text((12, y - 26), ten_o, font=chu(17, True), fill="black"); T.paste(o, (12, y))
    for j, t in enumerate(MO_HINH):
        x = TRAI + 50 + j * (O + KC); d.multiline_text((x + O / 2, 74), TEN_HIEN[t], font=chu(15, True), fill="black", anchor="mm", align="center")
        for i, s in enumerate(SEEDS):
            y = TREN + i * (O + CT + KC); r = TRA[ten, t, s]; T.paste(o_anh(ten, DU_DOAN[t, s][ten], k, O, O)[0], (x, y))
            d.text((x + O / 2, y + O + 3), f"Dice {so_vn(r.dice)}", font=chu(15, True), fill="black", anchor="ma")
            d.text((x + O / 2, y + O + 21), r.ket_luan, font=chu(14), fill="black" if r.ket_luan == "đúng loại" else (200, 0, 0), anchor="ma")
            if j == 0: d.text((x - 8, y + O / 2), f"seed\\n{s}", font=chu(14), fill="black", anchor="rm", align="right")
    return T

for ten in tqdm(ANH):
    thu_muc = f"{TAM}/anh/{'u_ac' if LOAI[ten] == 2 else 'u_lanh'}"; os.makedirs(thu_muc, exist_ok=True)
    ve_mot_anh(ten).save(f"{thu_muc}/{TB[ten]:.2f}_{ten}.jpg", quality=88)
mau_xem = ve_mot_anh("IMG000141"); display(mau_xem.resize((1400, 1400 * mau_xem.height // mau_xem.width)))
''')
md('''
## 6. Hình 5 cho bài báo (đen trắng)

Muốn đổi ảnh thì sửa `CHON` rồi chạy lại riêng cell này. Xám: u lành. Trắng: u ác. Nét chấm: viền mask thật.
''')
code('''
CHON = ["IMG001471", "IMG000463", "IMG000141", "IMG000886", "IMG001349", "IMG000536"]    # mỗi ảnh một hàng
SEED_VE = 43

!apt-get -qq install -y fonts-liberation > /dev/null 2>&1
import matplotlib.pyplot as plt
from matplotlib import font_manager
for p in glob.glob("/usr/share/fonts/truetype/liberation*/LiberationSerif*.ttf"): font_manager.fontManager.addfont(p)
co = {f.name for f in font_manager.fontManager.ttflist}

def ghi(b, dong, y0=-8, buoc=8.3):       # chữ dưới ô, mọi ô cùng một đường chân chữ
    for i, c in enumerate(dong):
        b.annotate(c, (0.5, 0), xycoords="axes fraction", xytext=(0, y0 - i * buoc), textcoords="offset points", ha="center", va="baseline")

def ve_hinh5(chon, seed, file):
    with plt.rc_context({"font.family": "Liberation Serif" if "Liberation Serif" in co else "DejaVu Serif", "font.size": 8.5}):
        cot, H = 2 + len(MO_HINH), 0.88 * len(chon) + 0.3; fig, ax = plt.subplots(len(chon), cot, figsize=(6.3, H), squeeze=False,
                gridspec_kw=dict(wspace=0.05, hspace=0.5, left=0.025, right=0.999, top=1 - 0.32 / H, bottom=0.28 / H))
        for i, ten in enumerate(chon):
            a = GOC[ten]; h, w = a.shape; k = khung(ten, [DU_DOAN[t, seed][ten] for t in MO_HINH]); kx, ky = (k[0] * w, k[2] * w), (k[1] * h, k[3] * h)
            cs, _ = cv2.findContours((NHAN_GOC[ten] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for j in range(cot):
                b = ax[i, j]; b.set_xticks([]); b.set_yticks([]); [v.set_visible(False) for v in b.spines.values()]
                if j == 0:
                    b.imshow(a, cmap="gray", vmin=0, vmax=255)
                    for mau, day in (("k", 1.8), ("w", 0.9)): b.add_patch(plt.Rectangle((kx[0], ky[0]), kx[1] - kx[0], ky[1] - ky[0], fill=False, ec=mau, lw=day))
                    b.text(-0.04, 1, "abcdefghij"[i] + ")", transform=b.transAxes, ha="right", va="top", fontweight="bold")
                    ghi(b, ["u " + LOP[LOAI[ten]]])
                    continue
                m = NHAN_GOC[ten] if j == 1 else cv2.resize(DU_DOAN[MO_HINH[j - 2], seed][ten], (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
                b.imshow(np.array([0, 140, 255], np.uint8)[m], cmap="gray", vmin=0, vmax=255, interpolation="nearest"); b.set_xlim(kx); b.set_ylim(ky[::-1])
                if j == 1: ghi(b, ["u " + LOP[LOAI[ten]]]); continue
                for c in cs:
                    c = np.vstack([c[:, 0], c[:1, 0]]); b.plot(c[:, 0], c[:, 1], color="k", lw=1.3); b.plot(c[:, 0], c[:, 1], color="w", lw=0.8, ls=(0, (1.2, 1.2)))
                r = TRA[ten, MO_HINH[j - 2], seed]; ghi(b, [so_vn(r.dice), r.ket_luan])
        for j, n in enumerate(["Ảnh gốc", "Mask thật"] + [TEN_HIEN[t] for t in MO_HINH]): 
            for i, c in enumerate(n.split("\\n")[::-1]): ax[0, j].annotate(c, (0.5, 1), xycoords="axes fraction", xytext=(0, 4 + 9 * i), textcoords="offset points", ha="center", va="baseline")
        fig.savefig(file, dpi=400); plt.show(); plt.close(fig)

os.makedirs(RA, exist_ok=True)
ve_hinh5(CHON, SEED_VE, f"{TAM}/hinh5.png"); shutil.copy(f"{TAM}/hinh5.png", f"{RA}/hinh5.png")
print("Đã lưu", f"{RA}/hinh5.png")
''')
md("## 7. Lưu lên Drive và tải về máy")
code('''
ZIP = "/content/ket_qua_test_280_anh.zip"
if os.path.exists(ZIP): os.remove(ZIP)
shutil.make_archive(ZIP[:-4], "zip", TAM)
shutil.rmtree(f"{RA}/anh", ignore_errors=True)
shutil.copytree(TAM, RA, dirs_exist_ok=True); shutil.copy(ZIP, RA)
so_anh = len(glob.glob(f"{RA}/anh/*/*.jpg")); assert so_anh == len(ANH), f"Mới lưu được {so_anh}/{len(ANH)} ảnh lên Drive, chạy lại cell này"
print(f"Đã lưu {so_anh} ảnh, dice_tung_anh.xlsx và hinh5.png vào {RA}. File zip {os.path.getsize(ZIP) / 1e6:.0f} MB.")
if TU_TAI_VE:
    files.download(ZIP)      # trình duyệt hỏi thì bấm cho phép; không thấy tải thì lấy file zip này trong thư mục trên Drive
''')
nb={"cells":[{"cell_type":k,"metadata":{},"source":s.splitlines(True),**({"outputs":[],"execution_count":None} if k=="code" else {})} for k,s in c],
 "metadata":{"colab":{"provenance":[],"toc_visible":True},"kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
for i,x in enumerate(nb["cells"]): x["id"]=f"c{i:02d}"
json.dump(nb,open(os.path.join(GOC, 'test_280_anh_7_mo_hinh.ipynb'), 'w', encoding='utf8'),ensure_ascii=False,indent=1)
print(len(c),'cells')
