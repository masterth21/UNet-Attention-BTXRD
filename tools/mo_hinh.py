"""U-Net một nhánh (encoder ResNet50V2) + khối attention ở bottleneck hoặc ở skip s3, s4.

Ba lõi attention lấy từ models/attention_cores.py (repo DualDecoder-BoneTumor-Seg, bản tháng 10).
Riêng Log-Linear được viết lại cho đỡ tốn bộ nhớ, kết quả tính không đổi.
"""
import math
import tensorflow as tf

L = tf.keras.layers

# tên thí nghiệm -> (loại attention, vị trí)
THI_NGHIEM = {
    "khong_attention": (None, None),
    "nala_bottleneck": ("nala", "bottleneck"),
    "nala_skip": ("nala", "skip"),
    "loglinear_bottleneck": ("loglinear", "bottleneck"),
    "loglinear_skip": ("loglinear", "skip"),
    "multipole_bottleneck": ("multipole", "bottleneck"),
    "multipole_skip": ("multipole", "skip"),
}


class NaLaCore(L.Layer):
    """NaLaFormer: linear attention có xét độ lớn (norm) của Q và K."""

    def __init__(self, d_model, num_heads, lambda_q=3.0, tau=0.5, lambda_k=3.0, eps=1e-6, **kw):
        super().__init__(**kw)
        self.d, self.h, self.hd = d_model, num_heads, d_model // num_heads
        self.lambda_q, self.tau, self.lambda_k, self.eps = lambda_q, tau, lambda_k, eps

    def build(self, s):
        self.cpe_q = L.DepthwiseConv2D(3, padding="same", use_bias=False)
        self.cpe_kv = L.DepthwiseConv2D(3, padding="same", use_bias=False)
        self.W_q = L.Dense(self.d, use_bias=False)
        self.W_k = L.Dense(self.d, use_bias=False)
        self.W_v = L.Dense(self.d, use_bias=False)
        self.gate = L.Dense(self.d)
        self.ln = L.LayerNormalization(epsilon=1e-5)
        self.W_o = L.Dense(self.d, use_bias=False)
        super().build(s)

    @staticmethod
    def _pow(x, p):
        return tf.exp(p * tf.math.log(tf.abs(x) + 1e-6))

    def call(self, x):
        H, W = x.shape[1], x.shape[2]
        xq, xk = x + self.cpe_q(x), x + self.cpe_kv(x)
        cat = lambda t: tf.reshape(t, [-1, H * W, self.h, self.hd])
        Q, K, V = cat(self.W_q(xq)), cat(self.W_k(xk)), cat(self.W_v(xk))
        nq = tf.norm(Q, axis=-1, keepdims=True); dq = Q / (nq + self.eps)
        nk = tf.norm(K, axis=-1, keepdims=True); dk = K / (nk + self.eps)
        tq, tk = math.pi / 4 * tf.tanh(dq), math.pi / 4 * tf.tanh(dk)
        pq = self._pow(dq, self.lambda_q * (self.tau + tf.tanh(nq)))
        pk = self._pow(K, self.lambda_k)
        fq = tf.concat([pq * tf.cos(tq), pq * tf.sin(tq)], -1)
        fk = tf.concat([pk * tf.cos(tk), pk * tf.sin(tk)], -1)
        S = tf.einsum("bnhi,bnhj->bhij", fk, V)
        num = tf.clip_by_value(tf.einsum("bnhi,bhij->bnhj", fq, S), -1e4, 1e4)
        den = tf.einsum("bnhi,bhi->bnh", fq, tf.reduce_sum(fk, 1))[..., None]
        out = tf.reshape(num / (den + self.eps), [-1, H, W, self.d])
        return self.W_o(self.ln(out) * tf.nn.swish(self.gate(x)))


class LogLinearCore(L.Layer):
    """Log-Linear attention chuyển sang ảnh 2D: gộp K^T V theo cây tứ phân (1, 2, 4, 8... điểm ảnh).

    Mức 0 là chính điểm ảnh đó, mức l là vòng ngoài giữa ô 2^(l-1) và ô 2^l chứa nó,
    mỗi mức có trọng số học được.
    """

    def __init__(self, d_model, num_heads, max_L=10, **kw):
        super().__init__(**kw)
        self.d, self.h, self.hd, self.max_L = d_model, num_heads, d_model // num_heads, max_L

    def build(self, s):
        self.W_q = L.Dense(self.d, use_bias=False)
        self.W_k = L.Dense(self.d, use_bias=False)
        self.W_v = L.Dense(self.d, use_bias=False)
        self.W_o = L.Dense(self.d, use_bias=False)
        self.gn = L.GroupNormalization(groups=self.h)
        self.lam = L.Dense(self.h * (self.max_L + 1))
        super().build(s)

    def call(self, x):
        H, W, h, hd = x.shape[1], x.shape[2], self.h, self.hd
        nL = int(math.ceil(math.log2(max(H, W)))) if max(H, W) > 1 else 0
        P = 2 ** nL
        cat = lambda t: tf.reshape(t, [-1, H, W, h, hd])
        Q = tf.math.l2_normalize(cat(self.W_q(x)), -1)
        K = tf.math.l2_normalize(cat(self.W_k(x)), -1)
        V = cat(self.W_v(x))
        dem = [[0, 0], [0, P - H], [0, P - W], [0, 0], [0, 0]]
        Qp, Kp, Vp = tf.pad(Q, dem), tf.pad(K, dem), tf.pad(V, dem)
        m = tf.pad(tf.ones([1, H, W, 1]), [[0, 0], [0, P - H], [0, P - W], [0, 0]])
        lam = tf.reshape(tf.nn.softplus(self.lam(x)), [-1, H, W, h, self.max_L + 1])

        qS_truoc = dem_truoc = 0.0
        out = 0.0
        for l in range(nL + 1):
            c = 2 ** l                                      # cạnh ô ở mức l
            n = P // c
            if l == 0:
                qS = tf.reduce_sum(Qp * Kp, -1, keepdims=True) * Vp
            else:
                chia = lambda t: tf.reshape(tf.transpose(tf.reshape(t, [-1, n, c, n, c, h, hd]),
                                                         [0, 1, 3, 5, 2, 4, 6]), [-1, h, c * c, hd])
                q, k, v = chia(Qp), chia(Kp), chia(Vp)
                qS = tf.matmul(q, tf.matmul(k, v, transpose_a=True))
                qS = tf.transpose(tf.reshape(qS, [-1, n, n, h, c, c, hd]), [0, 1, 4, 2, 5, 3, 6])
                qS = tf.reshape(qS, [-1, P, P, h, hd])
            so = tf.nn.avg_pool2d(m, c, c, "VALID") * float(c * c)
            so = tf.repeat(tf.repeat(so, c, 1), c, 2)[..., None]
            vong = (qS - qS_truoc) / tf.maximum(so - dem_truoc, 1.0)
            out += lam[..., l:l + 1] * vong[:, :H, :W]
            qS_truoc, dem_truoc = qS, so
        return self.W_o(self.gn(tf.reshape(out, [-1, H, W, self.d])))


class MultipoleCore(L.Layer):
    """Multipole (MANO): attention trong cửa sổ ở nhiều độ phân giải, cộng dồn từ thô lên mịn."""

    def __init__(self, d_model, num_heads, w=8, levels=3, **kw):
        super().__init__(**kw)
        self.d, self.h, self.hd, self.w, self.levels = d_model, num_heads, d_model // num_heads, w, levels

    def build(self, s):
        self.D = L.Conv2D(self.d, 2, strides=2)
        self.U = L.Conv2DTranspose(self.d, 2, strides=2)
        self.W_q = L.Dense(self.d, use_bias=False)
        self.W_k = L.Dense(self.d, use_bias=False)
        self.W_v = L.Dense(self.d, use_bias=False)
        self.W_o = L.Dense(self.d, use_bias=False)
        super().build(s)

    def _attn(self, q, k, v):
        a = tf.nn.softmax(tf.matmul(q, k, transpose_b=True) / math.sqrt(self.hd))
        return tf.matmul(a, v)

    def _cua_so(self, x):
        H, W, w, h, hd = x.shape[1], x.shape[2], self.w, self.h, self.hd
        if H <= w or W <= w:
            f = lambda t: tf.transpose(tf.reshape(t, [-1, H * W, h, hd]), [0, 2, 1, 3])
            o = self._attn(f(self.W_q(x)), f(self.W_k(x)), f(self.W_v(x)))
            return tf.reshape(tf.transpose(o, [0, 2, 1, 3]), [-1, H, W, self.d])
        Hp, Wp = -(-H // w) * w, -(-W // w) * w
        xp = tf.pad(x, [[0, 0], [0, Hp - H], [0, Wp - W], [0, 0]])
        f = lambda t: tf.reshape(tf.transpose(tf.reshape(t, [-1, Hp // w, w, Wp // w, w, h, hd]),
                                              [0, 1, 3, 5, 2, 4, 6]), [-1, h, w * w, hd])
        o = self._attn(f(self.W_q(xp)), f(self.W_k(xp)), f(self.W_v(xp)))
        o = tf.transpose(tf.reshape(o, [-1, Hp // w, Wp // w, h, w, w, hd]), [0, 1, 4, 2, 5, 3, 6])
        return tf.reshape(o, [-1, Hp, Wp, self.d])[:, :H, :W]

    def call(self, x):
        H, W = x.shape[1], x.shape[2]
        n = min(self.levels, int(math.floor(math.log2(min(H, W)))))
        f = 2 ** n
        z = [tf.pad(x, [[0, 0], [0, (f - H % f) % f], [0, (f - W % f) % f], [0, 0]])]
        for _ in range(n):
            z.append(self.D(z[-1]))
        a = [self._cua_so(t) for t in z]
        o = a[-1]
        for l in range(n - 1, -1, -1):
            o = self.U(o)[:, :a[l].shape[1], :a[l].shape[2]] + a[l]
        return self.W_o(o[:, :H, :W])


LOI = {"nala": NaLaCore, "loglinear": LogLinearCore, "multipole": MultipoleCore}


def ma_hoa_vi_tri(h, w, d):
    """Mã hoá vị trí sin/cos 2D, d chia hết cho 4."""
    nua = d // 2
    om = 1.0 / (10000.0 ** (2.0 * tf.range(nua // 2, dtype=tf.float32) / nua))
    f = lambda n: tf.concat([tf.sin(tf.range(n, dtype=tf.float32)[:, None] * om),
                             tf.cos(tf.range(n, dtype=tf.float32)[:, None] * om)], -1)
    return tf.concat([tf.repeat(f(h)[:, None], w, 1), tf.repeat(f(w)[None], h, 0)], -1)[None]


class KhoiAttention(L.Layer):
    """x + proj_out(khối transformer(proj_in(x))). proj_out khởi tạo 0 nên lúc đầu mạng đúng bằng U-Net gốc."""

    def __init__(self, loai, d_model, depth, num_heads=8, dropout=0.1, **kw):
        super().__init__(**kw)
        self.loai, self.d, self.depth, self.heads, self.p = loai, d_model, depth, num_heads, dropout

    def build(self, s):
        self.vao = L.Dense(self.d, use_bias=False)
        self.ra = L.Dense(s[-1], use_bias=False, kernel_initializer="zeros")
        self.ln1 = [L.LayerNormalization(epsilon=1e-5) for _ in range(self.depth)]
        self.loi = [LOI[self.loai](self.d, self.heads) for _ in range(self.depth)]
        self.ln2 = [L.LayerNormalization(epsilon=1e-5) for _ in range(self.depth)]
        self.f1 = [L.Dense(4 * self.d, activation="gelu") for _ in range(self.depth)]
        self.f2 = [L.Dense(self.d) for _ in range(self.depth)]
        self.dr = [L.Dropout(self.p) for _ in range(2 * self.depth)]
        super().build(s)

    def call(self, x, training=None):
        z = self.vao(x) + ma_hoa_vi_tri(x.shape[1], x.shape[2], self.d)
        for i in range(self.depth):
            z = z + self.loi[i](self.ln1[i](z))
            t = self.dr[2 * i](self.f1[i](self.ln2[i](z)), training=training)
            z = z + self.dr[2 * i + 1](self.f2[i](t), training=training)
        return x + self.ra(z)


def tao_mo_hinh(ten, img=320, so_lop=3, weights="imagenet"):
    loai, vi_tri = THI_NGHIEM[ten]
    enc = tf.keras.applications.ResNet50V2(include_top=False, weights=weights, input_shape=(img, img, 3))
    s1, s2, s3, s4 = [enc.get_layer(n).output for n in
                      ("conv1_conv", "conv2_block2_out", "conv3_block3_out", "conv4_block5_out")]
    x = enc.output
    # Hai vị trí có cùng tổng số khối attention: 2 khối ở bottleneck, hoặc 1 khối ở s3 + 1 khối ở s4
    if vi_tri == "bottleneck":
        x = KhoiAttention(loai, 256, 2, name=f"{loai}_bottleneck")(x)
    elif vi_tri == "skip":
        s3 = KhoiAttention(loai, 128, 1, name=f"{loai}_s3")(s3)
        s4 = KhoiAttention(loai, 256, 1, name=f"{loai}_s4")(s4)
    for ch, sk in zip((512, 256, 128, 64, 32), (s4, s3, s2, s1, None)):
        x = L.Conv2DTranspose(ch, 3, strides=2, padding="same")(x)
        if sk is not None:
            x = L.Concatenate()([x, sk])
        x = L.Conv2D(ch, 3, padding="same", activation="relu")(x)
        x = L.BatchNormalization()(x)
    y = L.Conv2D(so_lop, 1, activation="softmax", name="dau_ra")(x)
    return tf.keras.Model(enc.input, y, name=ten)
