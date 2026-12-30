"""Tạo lại notebook Colab từ các file trong tools/. Sửa code trong tools/ rồi chạy: python build_notebook.py"""
import os
import nbformat as nbf
GOC = os.path.dirname(os.path.abspath(__file__))
R=lambda f: open(os.path.join(GOC, 'tools', f), encoding='utf-8').read().rstrip('\n')
nb=nbf.v4.new_notebook(); C=[]
md=lambda t: C.append(nbf.v4.new_markdown_cell(t.strip('\n')))
co=lambda t: C.append(nbf.v4.new_code_cell(t.strip('\n')))
md('''
# So sánh 3 cơ chế attention × 2 vị trí trên U-Net một nhánh (BTXRD, chỉ ảnh có u)

**Cách chạy:** Runtime → Change runtime type → chọn GPU, rồi **Runtime → Run all**. Khi Colab hỏi quyền vào Drive thì bấm cho phép.

Bị ngắt giữa chừng thì cứ Run all lại: mô hình nào xong rồi sẽ được bỏ qua, mô hình đang dở sẽ train lại từ đầu. Đã train xong hết thì Run all chỉ tính lại bảng số liệu, để CPU cũng được.

| Mô hình | Attention | Vị trí |
|---|---|---|
| `khong_attention` | không có (mốc so sánh) | – |
| `nala_*` | NaLaFormer | bottleneck / skip (s3, s4) |
| `loglinear_*` | Log-Linear | bottleneck / skip (s3, s4) |
| `multipole_*` | Multipole | bottleneck / skip (s3, s4) |

Kết quả nằm trong `MyDrive/HoiNghi_NCT2027_attention/`:
- `bang_so_lieu/so_lieu_bai_bao.xlsx`: bảng số liệu, được cập nhật sau mỗi mô hình
- `runs/<mô hình>_s<seed>/`: log train, điểm từng ảnh test, mask dự đoán, trọng số
- `gui_claude.zip`: gửi lại file này để viết phần kết quả
''')
md('## 1. Cấu hình')
co('''
from google.colab import drive
drive.mount("/content/drive")

DATA_ZIP = "/content/drive/MyDrive/BTXRD_v2.zip"                 # file zip dữ liệu trên Drive
KET_QUA  = "/content/drive/MyDrive/HoiNghi_NCT2027_attention"    # thư mục kết quả riêng cho bài này

MO_HINH = ["khong_attention",
           "nala_bottleneck", "nala_skip",
           "loglinear_bottleneck", "loglinear_skip",
           "multipole_bottleneck", "multipole_skip"]
SEEDS = [42, 43, 44]    # xong cả 7 mô hình ở seed 42 rồi mới sang 43, 44; dừng lúc nào cũng có bảng dùng được

IMG, BATCH, EPOCHS, PATIENCE, LR = 320, 16, 100, 15, 1e-4        # dùng chung cho mọi mô hình, đừng đổi giữa chừng
LUU_TRONG_SO = True     # khoảng 180 MB mỗi lần train (21 lần: khoảng 4 GB); Drive gần đầy thì đặt False
TU_TAT = True           # chạy xong hết, không lỗi thì tự ngắt máy Colab để khỏi tốn unit
''')
md('## 2. Kiểm tra GPU, thư viện và file dữ liệu')
co('''
import os, glob, subprocess
gpu = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
print("GPU:", gpu or "KHÔNG CÓ")
con_thieu = [f"{t}_s{s}" for s in SEEDS for t in MO_HINH if not os.path.exists(f"{KET_QUA}/runs/{t}_s{s}/XONG")]
assert gpu or not con_thieu, "Chưa bật GPU: Runtime → Change runtime type → chọn GPU, rồi Run all lại"
if not con_thieu: print("Mọi mô hình đã train xong, chỉ tính lại bảng số liệu (không cần GPU)")
!python -c "import tensorflow as tf, keras, scipy, openpyxl, cv2; print('TensorFlow', tf.__version__, '| Keras', keras.__version__)" 2>/dev/null || pip install -q tensorflow scipy openpyxl opencv-python-headless

if not os.path.exists(DATA_ZIP):
    thay = [p for k in range(1, 5) for p in glob.glob("/content/drive/MyDrive/" + "*/" * (k - 1) + "*BTXRD*.zip")]
    dung = [p for p in thay if os.path.basename(p) == os.path.basename(DATA_ZIP)]
    assert dung, f"Không thấy {DATA_ZIP}. Các file zip có tên BTXRD trên Drive: {thay}. Sửa DATA_ZIP ở mục 1."
    DATA_ZIP = dung[0]
print("Dữ liệu:", DATA_ZIP, f"({os.path.getsize(DATA_ZIP) / 1e6:.0f} MB)")
os.makedirs(f"{KET_QUA}/runs", exist_ok=True); os.makedirs("/content/tools", exist_ok=True)
''')
md('## 3. Code (tự ghi ra máy Colab, không cần clone GitHub)')
for f in ('mo_hinh.py','du_lieu.py','train_eval.py','tong_hop.py'): co(f'%%writefile /content/tools/{f}\n'+R(f))
md('''
## 4. Chuẩn bị dữ liệu

Lấy phần `Split` của BTXRD_v2 (chỉ ảnh có u): train 1.307, val 280, test 280. Cell này tự dừng nếu số ảnh sai hoặc có ảnh trùng giữa các tập.
''')
co('''
import shutil
DATA = f"/content/data_{IMG}"
if not os.path.exists(f"{DATA}/ten_anh.json"):
    if not os.path.exists("/content/data.zip"):
        shutil.copy(DATA_ZIP, "/content/data.zip")
    !python /content/tools/du_lieu.py /content/data.zip {DATA} {IMG}
assert os.path.exists(f"{DATA}/ten_anh.json"), "Chuẩn bị dữ liệu chưa xong, đọc dòng DỪNG ở trên"
print("OK:", DATA)
''')
md('## 5. Chạy thử từng mô hình vài bước và ước tính thời gian')
co('''
import json, pandas as pd
xong = lambda t, s: os.path.exists(f"{KET_QUA}/runs/{t}_s{s}/XONG")
can_chay = [t for t in MO_HINH if any(not xong(t, s) for s in SEEDS)]
thu = []
for t in can_chay:
    r = subprocess.run(f"cd /content/tools && python train_eval.py --ten {t} --data {DATA} --batch {BATCH} --lr {LR} --thu 15",
                       shell=True, capture_output=True, text=True)
    d = [l for l in r.stdout.splitlines() if l.startswith("THU ")]
    assert d, f"{t} chạy thử bị lỗi:\\n{r.stderr[-1500:]}"
    thu.append(json.loads(d[0][4:])); print("OK", t)
if thu:
    thu = pd.DataFrame(thu); display(thu.round(2))
    g = sum(thu.set_index("ten").giay_moi_epoch[t] for t in can_chay for s in SEEDS if not xong(t, s)) / 3600
    print(f"Còn {sum(not xong(t, s) for t in can_chay for s in SEEDS)} lần train. Ước tính tổng: "
          f"{g * min(30, EPOCHS):.1f} giờ nếu mỗi lần dừng ở epoch {min(30, EPOCHS)}, tối đa {g * EPOCHS:.1f} giờ nếu chạy đủ {EPOCHS} epoch (chưa tính lúc chấm điểm).")
''')
md('## 6. Train và chấm điểm\n\nBảng số liệu trên Drive được cập nhật sau mỗi mô hình.')
co('''
loi = []
for s in SEEDS:
    for t in MO_HINH:
        if xong(t, s):
            print(f"[đã xong] {t}_s{s}"); continue
        print(f"\\n===== {t}, seed {s} =====")
        !cd /content/tools && python train_eval.py --ten {t} --seed {s} --data {DATA} --ra {KET_QUA}/runs/{t}_s{s} --epochs {EPOCHS} --batch {BATCH} --lr {LR} --patience {PATIENCE} --luu_trong_so {int(LUU_TRONG_SO)} 2>&1 | grep --line-buffered -v -E "^(I0000|W0000|E0000|WARNING: All log)"
        if xong(t, s):
            !python /content/tools/tong_hop.py {KET_QUA} {DATA} > /dev/null
        else:
            loi.append(f"{t}_s{s}")
print("\\nLỖI, cần chạy lại:" if loi else "\\nXong toàn bộ.", *loi)
''')
md('## 7. Bảng số liệu cho bài báo\n\nCác chỉ số được tính sau khi bỏ mọi vùng dự đoán nhỏ hơn 5 điểm ảnh, xem chú thích đầu file `tong_hop.py`.')
co('''
!python /content/tools/tong_hop.py {KET_QUA} {DATA}
for f in ["2_so_voi_khong_attention", "2c_bo_seed_thap_nhat", "2b_skip_so_voi_bottleneck", "3_theo_nhom", "4_loai_u"]:
    try:
        x = pd.read_csv(f"{KET_QUA}/bang_so_lieu/{f}.csv"); print("\\n" + f); display(x.round(4))
    except pd.errors.EmptyDataError:
        print("\\n" + f + ": chưa đủ mô hình để so sánh")
drive.flush_and_unmount(); print("Đã ghi hết lên Drive. Gửi lại file gui_claude.zip.")
if TU_TAT and not loi:
    from google.colab import runtime
    runtime.unassign()
''')
for i, c in enumerate(C):
    c['id'] = f'cell-{i:02d}'
nb.cells=C
nb.metadata={'accelerator':'GPU','colab':{'provenance':[],'gpuType':'A100'},'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python'}}
nbf.validate(nb); nbf.write(nb,os.path.join(GOC, 'train_attention_UNet_HoiNghi2027.ipynb')); print(len(C))
