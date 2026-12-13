# MultiSurv với Cross-Attention Inter-Fusion trước Max Fusion

## 1. Mục tiêu

MultiSurv baseline nhận bốn modality của một bệnh nhân:

- clinical features;
- mRNA expression;
- miRNA expression;
- CNV (copy-number variation).

Mỗi modality được mã hóa bằng một MLP thành vector 512 chiều. MultiSurv gốc dùng **element-wise maximum** để fusion:

\[
z_j=\max(h_{c,j},h_{m,j},h_{r,j},h_{n,j}),
\qquad j=1,\ldots,512.
\]

Trong đó:

- \(h_c\): clinical representation;
- \(h_m\): mRNA representation;
- \(h_r\): miRNA representation;
- \(h_n\): CNV representation.

Hạn chế của baseline là bốn vector chỉ gặp nhau ở bước max fusion. Trước bước đó, mRNA không biết clinical nói gì, CNV không biết mRNA biểu hiện ra sao, và mô hình không học trực tiếp quan hệ liên-modal.

Giải pháp đề xuất là thêm một **all-to-all cross-attention inter-fusion module** trước max fusion.

Pipeline mới:

```text
Clinical ── MLP ── h_c ──┐
mRNA     ── MLP ── h_m ──┤
miRNA    ── MLP ── h_r ──┼──> Cross-attention inter-fusion
CNV      ── MLP ── h_n ──┘             ↓
                             cross-modal representations
                                       ↓
                              residual + FFN + LayerNorm
                                       ↓
                              element-wise max fusion
                                       ↓
                              discrete-time survival head
                                       ↓
                                 survival curve S(t)
```

Điểm quan trọng: đây là **cross-attention**, không phải self-attention thông thường. Mỗi modality làm Query, còn ba modality khác làm Key/Value.

---

## 2. Các encoder đơn modality

Với bệnh nhân \(i\), gọi đầu vào của bốn modality là:

\[
x_c^i,\quad x_m^i,\quad x_r^i,\quad x_n^i.
\]

Mỗi modality có một encoder riêng:

\[
h_c=f_c(x_c),
\]

\[
h_m=f_m(x_m),
\]

\[
h_r=f_r(x_r),
\]

\[
h_n=f_n(x_n).
\]

Mỗi vector có kích thước:

\[
h_c,h_m,h_r,h_n\in\mathbb{R}^{512}.
\]

Một MLP encoder có thể dùng dạng:

```text
Linear(input_dim, hidden_dim)
BatchNorm1d
ReLU
Dropout
Linear(hidden_dim, 512)
LayerNorm hoặc BatchNorm1d
```

Không nên dùng chung một MLP cho cả bốn modality vì clinical, mRNA, miRNA và CNV có phân phối và ý nghĩa khác nhau.

### Chuẩn hóa đầu vào

Trước MLP nên chuẩn hóa riêng từng modality:

- clinical liên tục: z-score;
- clinical categorical: embedding hoặc one-hot + chuẩn hóa phù hợp;
- mRNA: log-transform nếu cần, sau đó z-score theo gene;
- miRNA: log-transform/variance filtering rồi z-score;
- CNV: chuẩn hóa theo feature và xử lý missing value.

Các tham số chuẩn hóa phải được fit trên training fold בלבד, không được fit trên toàn bộ dataset trước cross-validation.

---

## 3. Cross-attention inter-fusion

### 3.1. Ý tưởng

Với từng modality, ta dùng representation của chính nó làm Query và dùng ba modality còn lại làm Key/Value.

Ví dụ với mRNA:

```text
mRNA query clinical, miRNA và CNV
```

Mục đích là tạo một representation mRNA mới đã được bổ sung thông tin từ các modality khác.

### 3.2. Clinical query omics

Clinical làm Query:

\[
Q_c=h_cW_Q^c.
\]

Ba modality còn lại làm Key và Value:

\[
H_{-c}=\begin{bmatrix}h_m\\h_r\\h_n\end{bmatrix},
\]

\[
K_c=H_{-c}W_K^c,
\qquad
V_c=H_{-c}W_V^c.
\]

Cross-attention:

\[
a_c=\operatorname{softmax}
\left(
\frac{Q_cK_c^T}{\sqrt d}
\right)V_c.
\]

Ở đây \(a_c\in\mathbb{R}^{512}\) là thông tin omics mà clinical đã truy vấn.

### 3.3. mRNA query các modality khác

\[
Q_m=h_mW_Q^m,
\]

\[
H_{-m}=\begin{bmatrix}h_c\\h_r\\h_n\end{bmatrix},
\]

\[
a_m=\operatorname{softmax}
\left(
\frac{Q_m(H_{-m}W_K^m)^T}{\sqrt d}
\right)(H_{-m}W_V^m).
\]

Tương tự:

\[
a_r=\operatorname{CrossAttn}(h_r,[h_c,h_m,h_n]),
\]

\[
a_n=\operatorname{CrossAttn}(h_n,[h_c,h_m,h_r]).
\]

### 3.4. Ý nghĩa của attention weights

Với mỗi modality, attention tạo ra ba trọng số. Ví dụ:

\[
A_m=[0.10,0.25,0.65].
\]

Điều này có thể được hiểu là representation mRNA đang sử dụng:

- 10% clinical;
- 25% miRNA;
- 65% CNV.

Không nên diễn giải các trọng số này ngay lập tức như quan hệ sinh học nhân quả. Chúng là trọng số mô hình dùng để kết hợp representation, nhưng có thể dùng cho phân tích giải thích sau khi kiểm tra độ ổn định qua nhiều fold và seed.

---

## 4. Residual, FFN và representation sau inter-fusion

Cross-attention không nên ghi đè hoàn toàn representation gốc. Với modality \(q\), dùng residual:

\[
u_q=\operatorname{LayerNorm}(h_q+a_q).
\]

Sau đó dùng feed-forward network:

\[
\operatorname{FFN}(u_q)
=W_2\,\sigma(W_1u_q+b_1)+b_2.
\]

Representation cuối cùng của modality \(q\) là:

\[
\tilde h_q
=\operatorname{LayerNorm}\big(u_q+\operatorname{FFN}(u_q)\big).
\]

Áp dụng cho bốn modality:

\[
\tilde h_c,\tilde h_m,\tilde h_r,\tilde h_n\in\mathbb{R}^{512}.
\]

Residual có ba lợi ích:

1. giữ lại thông tin riêng của từng modality;
2. giảm nguy cơ cross-attention làm mất tín hiệu gốc;
3. giúp training ổn định hơn khi dataset TCGA có kích thước không quá lớn.

---

## 5. Max fusion sau inter-fusion

Sau khi bốn vector đã trao đổi thông tin, giữ nguyên fusion của MultiSurv:

\[
z_j=\max\left(
\tilde h_{c,j},
\tilde h_{m,j},
\tilde h_{r,j},
\tilde h_{n,j}
\right).
\]

Kết quả:

\[
z\in\mathbb{R}^{512}.
\]

Điểm quan trọng là giá trị được chọn bởi max không còn là feature độc lập. Ví dụ nếu chiều 127 lấy giá trị từ mRNA, giá trị đó đã được cập nhật bằng clinical, miRNA và CNV trước khi max được thực hiện.

Nói cách khác:

```text
Baseline:
max(h_c, h_m, h_r, h_n)

Proposed:
max(h̃_c, h̃_m, h̃_r, h̃_n)
```

Trong đó:

\[
h̃_q=\text{cross-attention}(h_q,\text{other modalities})+h_q.
\]

---

## 6. Discrete-time survival head

Vector fused \(z\) được đưa vào survival head:

\[
\hat{p}=g_{surv}(z)
\in(0,1)^{30}.
\]

Mỗi \(\hat p_k\) là xác suất sống qua khoảng thời gian thứ \(k\), với điều kiện bệnh nhân đã sống đến đầu khoảng đó:

\[
\hat p_k=P(T>t_k\mid T>t_{k-1},z).
\]

Đường cong sống còn được tính bằng tích lũy:

\[
\hat S(t_k)=\prod_{j=1}^{k}\hat p_j.
\]

Nếu survival head xuất ra logits \(l_k\), dùng:

\[
\hat p_k=\sigma(l_k).
\]

Không nên dùng sigmoid độc lập rồi xem các output là survival probabilities không điều kiện; cần tích lũy để đảm bảo survival curve không tăng theo thời gian.

---

## 7. Loss cho discrete-time survival

Có thể dùng discrete-time negative log-likelihood. Gọi:

- \(y_i\): interval xảy ra event của bệnh nhân \(i\);
- \(\delta_i=1\): event được quan sát;
- \(\delta_i=0\): censored.

Với conditional survival probability \(p_{ik}\), likelihood cho một bệnh nhân event ở interval \(y_i\) là:

\[
\mathcal{L}_i
=-
\left[
\sum_{k<y_i}\log(p_{ik})
+
\log(1-p_{i,y_i})
\right]
\quad\text{khi }\delta_i=1.
\]

Với censored patient:

\[
\mathcal{L}_i
=-
\sum_{k\le y_i}\log(p_{ik}).
\]

Tùy cách định nghĩa interval trong code, dấu event/survival có thể đảo; cần kiểm tra kỹ label convention trong implementation.

### Regularization đề xuất

Loss chính:

\[
\mathcal{L}_{surv}.
\]

Có thể thêm:

\[
\mathcal{L}
=\mathcal{L}_{surv}
+\lambda_{att}\mathcal{L}_{att}
+\lambda_{cons}\mathcal{L}_{cons}
+\lambda_{wd}\lVert\theta\rVert_2^2.
\]

Trong đó:

- \(\mathcal{L}_{att}\): regularization attention nếu muốn tránh một modality luôn chiếm ưu thế;
- \(\mathcal{L}_{cons}\): consistency giữa các augmentation hoặc seed;
- \(\lambda_{wd}\): weight decay.

Không nên thêm nhiều loss ngay từ đầu. Nên bắt đầu với \(\mathcal{L}_{surv}\), sau đó chỉ thêm regularization nếu ablation cho thấy cần thiết.

---

## 8. Có nên dùng một cross-attention module chung không?

Có hai lựa chọn.

### Lựa chọn A: shared cross-attention

Mọi modality dùng chung \(W_Q,W_K,W_V\):

\[
a_q=\operatorname{CrossAttn}(h_q,H_{-q}).
\]

Ưu điểm:

- ít tham số;
- phù hợp dataset nhỏ;
- giảm overfitting.

Nhược điểm:

- clinical–gene interaction và gene–CNV interaction có thể khác nhau nhưng bị ép dùng cùng một phép biến đổi.

### Lựa chọn B: modality-specific cross-attention

Mỗi modality có projection riêng:

\[
a_q=\operatorname{CrossAttn}_q(h_q,H_{-q}).
\]

Ưu điểm:

- linh hoạt hơn;
- cho phép mRNA tương tác với CNV khác cách clinical tương tác với mRNA.

Nhược điểm:

- nhiều tham số;
- dễ overfit TCGA.

Khuyến nghị ban đầu: dùng **shared hoặc partially shared projection**, hidden dimension 128 hoặc 256 trong attention, sau đó project về 512. Không nhất thiết attention phải có dimension 512.

---

## 9. Training strategy đề xuất

### 9.1. Không nên train toàn bộ từ đầu với learning rate lớn

TCGA thường không có số bệnh nhân đủ lớn cho một Transformer lớn. Nếu khởi tạo MLP + cross-attention + survival head cùng lúc bằng learning rate cao, mô hình dễ:

- overfit;
- attention collapse vào một modality;
- học shortcut từ clinical features;
- làm max fusion luôn chọn cùng một modality.

### 9.2. Giai đoạn 1: train baseline trước

Train MultiSurv gốc không có inter-fusion:

```text
4 MLP encoders → max fusion → survival head
```

Mục tiêu:

- kiểm tra preprocessing;
- kiểm tra label interval;
- có baseline C-index/IBS/Brier score;
- tạo checkpoint khởi tạo tốt cho phần encoder và survival head.

### 9.3. Giai đoạn 2: thêm cross-attention

Khởi tạo:

- MLP encoders từ checkpoint baseline;
- survival head từ checkpoint baseline;
- cross-attention và FFN khởi tạo Xavier/Kaiming.

Trong vài epoch đầu:

- freeze MLP encoders;
- train cross-attention, residual/FFN và survival head;
- dùng learning rate nhỏ cho survival head nếu cần.

Sau đó unfreeze toàn bộ và fine-tune end-to-end với learning rate nhỏ hơn.

Ví dụ learning-rate groups:

```text
MLP encoders:       1e-5 hoặc 3e-5
Cross-attention:    1e-4
FFN + LayerNorm:    1e-4
Survival head:      1e-4
```

Các giá trị này chỉ là điểm bắt đầu; phải chọn bằng validation trong từng training fold.

### 9.4. Warm-up và scheduler

Nên dùng:

- linear warm-up 5–10% tổng số update;
- cosine decay hoặc ReduceLROnPlateau;
- gradient clipping, ví dụ norm 1.0;
- AdamW thay vì Adam nếu weight decay được dùng rõ ràng.

### 9.5. Early stopping

Không early-stop chỉ theo training loss. Nên theo dõi:

- validation C-index;
- integrated Brier score;
- time-dependent AUC;
- calibration của survival curve.

Chọn checkpoint theo metric chính đã xác định trước, ví dụ validation C-index, nhưng báo cáo thêm calibration và Brier score.

---

## 10. Cách chống một modality áp đảo

Element-wise max có tính chất winner-take-all: gradient ở mỗi chiều chủ yếu đi qua modality đang đạt max. Vì vậy cần kiểm tra và kiểm soát modality dominance.

### 10.1. LayerNorm sau mỗi encoder

Đảm bảo các vector có scale tương tự:

\[
h_q\leftarrow\operatorname{LayerNorm}(h_q).
\]

### 10.2. Modality dropout

Trong training, ngẫu nhiên drop một modality với xác suất nhỏ, ví dụ 0.1–0.2. Khi đó mô hình không thể luôn dựa vào clinical hoặc mRNA.

Không drop tất cả modality cùng lúc, và không áp dụng modality dropout cho validation/test.

### 10.3. Theo dõi số lần được chọn bởi max

Đếm:

\[
r_q=
\frac{\#\{j:\tilde h_{q,j}=z_j\}}{512}.
\]

Nếu clinical luôn có \(r_c\approx1\), inter-fusion chưa thật sự giúp mô hình dùng đa modality.

### 10.4. Gating nhẹ trước max

Có thể dùng:

\[
\tilde h_q'=g_q\odot\tilde h_q,
\qquad g_q=\sigma(W_g[h_c,h_m,h_r,h_n]).
\]

Nhưng nên thử phiên bản không gating trước, vì max đã có cơ chế chọn feature và gating thêm có thể làm mô hình khó ổn định.

---

## 11. Ablation bắt buộc để chứng minh inter-fusion có ích

Không nên chỉ so sánh một model có và không có inter-fusion. Nên có ít nhất các ablation sau:

| Model | Cross-attention | Max fusion | Mục đích |
|---|---:|---:|---|
| A | Không | Có | MultiSurv baseline |
| B | Có | Không, concat | Đo tác dụng của cross-attention độc lập |
| C | Có | Có | Mô hình đề xuất |
| D | Self-attention | Có | Phân biệt self-attention và cross-attention |
| E | Cross-attention nhưng bỏ residual | Có | Kiểm tra vai trò residual |
| F | Cross-attention nhưng bỏ FFN | Có | Kiểm tra vai trò FFN |
| G | Cross-attention một chiều | Có | Ví dụ chỉ omics → clinical hoặc clinical → omics |
| H | Cross-attention hai chiều/all-to-all | Có | Kiểm tra hướng tương tác |

Mỗi model nên chạy cùng:

- cùng patient split;
- cùng preprocessing;
- cùng số seed;
- cùng early-stopping rule;
- cùng survival head.

Nếu không giữ các điều kiện này, chênh lệch có thể đến từ split hoặc training randomness thay vì inter-fusion.

---

## 12. Đánh giá cần báo cáo

### Discrimination

- C-index;
- time-dependent AUC;
- integrated AUC.

### Calibration

- integrated Brier score;
- calibration curve tại các mốc thời gian;
- calibration slope/intercept nếu có thể.

### Clinical utility

- Kaplan–Meier theo nhóm nguy cơ thấp/cao;
- log-rank test;
- decision-curve analysis nếu mục tiêu là ứng dụng lâm sàng.

### Robustness

- mean ± standard deviation qua nhiều seed;
- nhiều patient-level folds;
- modality ablation: bỏ clinical, bỏ mRNA, bỏ miRNA, bỏ CNV;
- missing-modality test.

Một model có C-index cao nhưng khi bỏ clinical thì sụt hoàn toàn có thể đang phụ thuộc vào shortcut, chưa chắc đã học tương tác sinh học tốt.

---

## 13. Pseudocode PyTorch

```python
class CrossAttention(nn.Module):
    def __init__(self, dim=512, attn_dim=128, dropout=0.1):
        super().__init__()
        self.q = nn.Linear(dim, attn_dim)
        self.k = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(dim, attn_dim)
        self.out = nn.Linear(attn_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, context):
        # query:   [B, 1, 512]
        # context: [B, 3, 512]
        q = self.q(query)                    # [B, 1, d]
        k = self.k(context)                  # [B, 3, d]
        v = self.v(context)                  # [B, 3, d]

        score = torch.matmul(q, k.transpose(-1, -2))
        score = score / (q.size(-1) ** 0.5)
        weight = torch.softmax(score, dim=-1)
        attended = torch.matmul(weight, v)  # [B, 1, d]

        return self.out(self.dropout(attended)), weight


class InterFusion(nn.Module):
    def __init__(self, dim=512, attn_dim=128, hidden=1024, dropout=0.1):
        super().__init__()

        self.cross = nn.ModuleDict({
            "clinical": CrossAttention(dim, attn_dim, dropout),
            "mrna": CrossAttention(dim, attn_dim, dropout),
            "mirna": CrossAttention(dim, attn_dim, dropout),
            "cnv": CrossAttention(dim, attn_dim, dropout),
        })

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, h_c, h_m, h_r, h_n):
        tokens = {
            "clinical": h_c.unsqueeze(1),
            "mrna": h_m.unsqueeze(1),
            "mirna": h_r.unsqueeze(1),
            "cnv": h_n.unsqueeze(1),
        }

        updated = {}
        weights = {}

        for name, query in tokens.items():
            context = torch.cat(
                [tokens[k] for k in tokens if k != name], dim=1
            )
            cross, attn = self.cross[name](query, context)
            updated[name] = self.norm1(query + cross)
            weights[name] = attn

        output = {}
        for name, x in updated.items():
            output[name] = self.norm2(x + self.ffn(x)).squeeze(1)

        return output, weights
```

Max fusion:

```python
cross_modal, attn = inter_fusion(h_c, h_m, h_r, h_n)

h_stack = torch.stack([
    cross_modal["clinical"],
    cross_modal["mrna"],
    cross_modal["mirna"],
    cross_modal["cnv"],
], dim=1)                         # [B, 4, 512]

z = h_stack.max(dim=1).values     # [B, 512]
survival_logits = survival_head(z)
survival_prob = torch.sigmoid(survival_logits)
survival_curve = torch.cumprod(survival_prob, dim=1)
```

---

## 14. Khuyến nghị cấu hình ban đầu

Một cấu hình thực tế, ưu tiên ổn định trên TCGA:

```text
Encoder output dimension: 512
Cross-attention dimension: 128 hoặc 256
Số cross-attention block: 1–2
FFN hidden dimension: 512 hoặc 1024
Dropout: 0.1–0.3
Optimizer: AdamW
Gradient clipping: 1.0
Warm-up: 5–10% số update
Modality dropout: 0.1, thử ablation 0.0/0.1/0.2
```

Không nên bắt đầu bằng nhiều attention blocks hoặc hidden dimension quá lớn. Với TCGA, mô hình nhỏ nhưng được regularize tốt thường đáng tin cậy hơn mô hình nhiều tham số.

---

## 15. Kết luận

Mô hình đề xuất vẫn giữ ý tưởng max fusion của MultiSurv, nhưng thêm inter-fusion trước đó:

\[
\boxed{
\text{MLP encoders}
\rightarrow
\text{cross-attention inter-fusion}
\rightarrow
\text{residual/FFN}
\rightarrow
\text{element-wise max}
\rightarrow
\text{survival head}
}
\]

Khác biệt cốt lõi là:

```text
MultiSurv gốc:
các modality độc lập → max

Mô hình mới:
mỗi modality query ba modality còn lại
→ tạo representation đã tương tác
→ max fusion
```

Để chứng minh mô hình tốt hơn, cần so sánh công bằng với baseline, kiểm tra ablation, theo dõi modality dominance và đánh giá cả discrimination lẫn calibration. Chỉ khi cross-attention cải thiện ổn định qua nhiều patient-level folds và seeds, đồng thời không phụ thuộc hoàn toàn vào một modality, mới có thể kết luận inter-fusion thực sự có ích.
