# U-Net + attention cho phân đoạn u xương (BTXRD)

So sánh 3 cơ chế attention (NaLaFormer, Log-Linear, Multipole) ở 2 vị trí (bottleneck, skip s3 + s4) trên U-Net một nhánh với encoder ResNet50V2, kèm một mô hình không attention làm mốc. Tổng cộng 7 mô hình.

## Chạy trên Colab

1. Mở `train_attention_UNet_HoiNghi2027.ipynb` bằng Colab, bật GPU, chọn **Run all**.
2. Dữ liệu: `MyDrive/BTXRD_v2.zip` (sửa `DATA_ZIP` ở mục 1 nếu tên khác). Notebook dùng phần `Split`, chỉ gồm ảnh có u: train 1.307, val 280, test 280.
3. Kết quả: `MyDrive/HoiNghi_NCT2027_attention/`, bảng số liệu là `bang_so_lieu/so_lieu_bai_bao.xlsx`.

Notebook đã chứa toàn bộ code nên không cần clone repo. Bị ngắt thì Run all lại, mô hình nào xong sẽ được bỏ qua.

Đã train xong hết mà chỉ muốn tính lại bảng số liệu: mở lại notebook rồi Run all, không cần GPU, không train lại.

## Xem dự đoán trên cả 280 ảnh test

`test_280_anh_7_mo_hinh.ipynb` vẽ mỗi ảnh một hình: ảnh gốc, mask thật, dự đoán của 7 mô hình kèm Dice, có phân biệt u lành và u ác. Notebook dùng lại mask đã lưu ở bước train nên không cần GPU. Kết quả nằm trong `MyDrive/HoiNghi_NCT2027_test_anh/` và một file zip tự tải về máy.

## Bỏ vùng dự đoán dưới 5 điểm ảnh

12 trong 21 mô hình gán nhãn u cho vài điểm ảnh lẻ ở góc ảnh trên gần hết tập test. Nếu để nguyên, tỷ lệ bỏ sót gần bằng 0 và HD95, ASSD tăng giả tạo. Vì vậy `tools/tong_hop.py` bỏ mọi vùng dự đoán nhỏ hơn 5 điểm ảnh (liên thông 8) trước khi chấm, như nhau cho cả 21 mô hình.

Quy tắc này được chọn sau khi đã xem kết quả test. Dice macro của từng lần chạy thay đổi không quá 0,0005. File `test_per_image.csv` trong từng run là điểm trước khi lọc, `test_per_image_loc5px.csv` là điểm sau khi lọc.

## Bảng số liệu

| Bảng trong `bang_so_lieu/` | Nội dung |
|---|---|
| `0_bang_bai_bao`, `1_ket_qua_tung_run`, `1b_trung_binh_seed` | chỉ số chính, từng run và trung bình 3 seed |
| `2_so_voi_khong_attention` | chênh lệch so với U-Net, bootstrap 5.000 lần theo ảnh, Wilcoxon + Holm, Welch giữa các seed |
| `2c_bo_seed_thap_nhat` | như bảng 2 nhưng bỏ lần chạy U-Net thấp nhất, để kiểm tra độ bền của kết luận |
| `2b_skip_so_voi_bottleneck` | so hai vị trí của cùng một cơ chế |
| `3_theo_nhom` | theo kích thước u và loại u |
| `4_loai_u` | tỷ lệ đúng loại, nhầm loại lành / ác, sai vị trí, bỏ sót |

## Các file

| File | Việc |
|---|---|
| `tools/mo_hinh.py` | U-Net và 3 khối attention |
| `tools/du_lieu.py` | đọc zip, thu ảnh về 320×320, kiểm tra số ảnh và ảnh trùng |
| `tools/train_eval.py` | train một mô hình, chọn epoch theo Dice macro trên val, chấm test |
| `tools/tong_hop.py` | bỏ vùng dưới 5 điểm ảnh, chấm lại từ mask đã lưu, gộp thành bảng và kiểm định |
| `build_notebook.py`, `build_notebook_test.py` | tạo lại hai notebook sau khi sửa `tools/` |
| `tests/test_mo_hinh.py` | kiểm tra mô hình, không cần GPU |

## Cấu hình chung

Ảnh 320×320, batch 16, Adam 1e-4 (clipnorm 1.0), tối đa 100 epoch, dừng sớm sau 15 epoch, seed 42, 43, 44. Augmentation: lật ngang, lật dọc, đổi sáng nhẹ. Loss: cross-entropy có trọng số + Dice có trọng số (nền 0,1; lành 0,4; ác 1,0).

## Nguồn code

- Ba lõi attention: `models/attention_cores.py` của [DualDecoder-BoneTumor-Seg](https://github.com/masterth21/DualDecoder-BoneTumor-Seg). Log-Linear được viết lại cho đỡ tốn bộ nhớ, kết quả không đổi.
- Khung U-Net và loss: [Bone-Tumor-Segmentation-improve](https://github.com/masterth21/Bone-Tumor-Segmentation-improve) (tháng 7/2026). Không dùng số liệu của bản đó cho Log-Linear và Multipole, vì hai lớp này ở đó được cài cùng một phép tính.
