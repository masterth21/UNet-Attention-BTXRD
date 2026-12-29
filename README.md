# U-Net + attention cho phân đoạn u xương (BTXRD)

So sánh 3 cơ chế attention (NaLaFormer, Log-Linear, Multipole) ở 2 vị trí (bottleneck, skip s3 + s4) trên U-Net một nhánh với encoder ResNet50V2, kèm một mô hình không attention làm mốc. Tổng cộng 7 mô hình.

## Chạy trên Colab

1. Mở `train_attention_UNet_HoiNghi2027.ipynb` bằng Colab, bật GPU, chọn **Run all**.
2. Dữ liệu: `MyDrive/BTXRD_v2.zip` (sửa `DATA_ZIP` ở mục 1 nếu tên khác). Notebook dùng phần `Split`, chỉ gồm ảnh có u: train 1.307, val 280, test 280.
3. Kết quả: `MyDrive/HoiNghi_NCT2027_attention/`, bảng số liệu là `bang_so_lieu/so_lieu_bai_bao.xlsx`.

Notebook đã chứa toàn bộ code nên không cần clone repo. Bị ngắt thì Run all lại, mô hình nào xong sẽ được bỏ qua.

## Các file

| File | Việc |
|---|---|
| `tools/mo_hinh.py` | U-Net và 3 khối attention |
| `tools/du_lieu.py` | đọc zip, thu ảnh về 320×320, kiểm tra số ảnh và ảnh trùng |
| `tools/train_eval.py` | train một mô hình, chọn epoch theo Dice macro trên val, chấm test |
| `tools/tong_hop.py` | gộp kết quả thành bảng, kiểm định Wilcoxon, McNemar, Holm, bootstrap |
| `build_notebook.py` | tạo lại notebook sau khi sửa `tools/` |
| `tests/test_mo_hinh.py` | kiểm tra mô hình, không cần GPU |

## Cấu hình chung

Ảnh 320×320, batch 16, Adam 1e-4 (clipnorm 1.0), tối đa 100 epoch, dừng sớm sau 15 epoch, seed 42, 43, 44. Augmentation: lật ngang, lật dọc, đổi sáng nhẹ. Loss: cross-entropy có trọng số + Dice có trọng số (nền 0,1; lành 0,4; ác 1,0).

## Nguồn code

- Ba lõi attention: `models/attention_cores.py` của [DualDecoder-BoneTumor-Seg](https://github.com/masterth21/DualDecoder-BoneTumor-Seg). Log-Linear được viết lại cho đỡ tốn bộ nhớ, kết quả không đổi.
- Khung U-Net và loss: [Bone-Tumor-Segmentation-improve](https://github.com/masterth21/Bone-Tumor-Segmentation-improve) (tháng 7/2026). Không dùng số liệu của bản đó cho Log-Linear và Multipole, vì hai lớp này ở đó được cài cùng một phép tính.
