"""Chạy: python tests/test_mo_hinh.py (cần tensorflow, không cần GPU hay dữ liệu)."""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import numpy as np
import tensorflow as tf
from mo_hinh import LOI, THI_NGHIEM, KhoiAttention, tao_mo_hinh

IMG = 64
x = tf.random.stateless_normal((2, IMG, IMG, 3), (1, 2))

# 1. Ba lõi phải là ba phép tính khác nhau (bản tháng 7 có Log-Linear trùng hệt Multipole)
so = {k: [tuple(w.shape) for w in (lambda c: (c(tf.zeros((1, 20, 20, 64))), c.get_weights())[1])(C(64, 8))] for k, C in LOI.items()}
assert len({str(v) for v in so.values()}) == 3, "Có hai lõi attention cùng cấu trúc trọng số"

# 2. Mỗi mô hình dựng được, mọi trọng số đều nhận gradient, và lúc khởi tạo bằng đúng U-Net gốc
goc = tao_mo_hinh("khong_attention", IMG, weights=None)
wg = [w for l in goc.layers for w in l.get_weights()]
for ten in THI_NGHIEM:
    m = tao_mo_hinh(ten, IMG, weights=None)
    chung = [v for l in m.layers if not isinstance(l, KhoiAttention) for v in l.weights]
    assert len(chung) == len(wg)
    for v, w in zip(chung, wg):
        v.assign(w)
    assert np.allclose(goc(x, training=False), m(x, training=False), atol=1e-6), ten
    for l in m.layers:
        if isinstance(l, KhoiAttention):
            l.ra.kernel.assign(tf.random.normal(l.ra.kernel.shape, stddev=0.02))
    with tf.GradientTape() as g:
        loss = -tf.reduce_mean(tf.math.log(m(x, training=True)[..., 1] + 1e-7))
    assert all(q is not None and np.isfinite(q).all() for q in g.gradient(loss, m.trainable_variables)), ten
    print(f"OK {ten:22s} {m.count_params() / 1e6:.2f} triệu tham số")
print("Đạt tất cả kiểm tra")
