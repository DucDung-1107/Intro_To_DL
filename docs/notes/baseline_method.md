# Baseline MultiSurv 4-modality

## Mục tiêu

Với mỗi bệnh nhân TCGA, baseline dự đoán đường cong sống sót toàn bộ (overall survival):

\[
S(t)=P(T>t),\quad t=1,\ldots,30\ \text{năm}
\]

`T` là thời gian từ chẩn đoán tới tử vong hoặc lần theo dõi cuối; `event=1` là tử vong, `event=0` là right-censored. Censoring **không** được coi là tử vong.

Baseline là bản 4 modality của MultiSurv: **Clinical + mRNA + miRNA + CNV**, không dùng WSI hay DNAm. Notebook triển khai là [`Train_MultiSurv_Paper_Faithful.ipynb`](../../notebooks/baselines/Train_MultiSurv_Paper_Faithful.ipynb).

## Dataset dùng để train

Dataset chuẩn để chạy strict baseline trên Kaggle:

```text
/kaggle/input/datasets/nguyenducdung1107/introdl-processed-comparable-tcga/
└── multisurv_paper_compatible/
    ├── full_dataset/
    │   ├── clinical.parquet
    │   ├── mRNA.parquet
    │   ├── miRNA.parquet
    │   ├── CNV.parquet
    │   ├── labels.parquet
    │   ├── availability.parquet
    │   └── dataset_manifest.json
    ├── labels.tsv
    └── clinical_matrix.tsv
```

Mỗi hàng của mọi bảng là **một bệnh nhân**, căn theo TCGA patient barcode (`TCGA-XX-YYYY`). `labels` là nguồn duy nhất của nhãn sống còn và split; tuyệt đối không đưa `time` hay `event` vào encoder clinical.

| Thành phần | Dạng sau tiền xử lý | Kích thước đầu vào strict |
|---|---|---:|
| Clinical | 9 biến category mã hoá + tuổi liên tục | 10 cột |
| mRNA | biểu hiện gene, chọn theo variance train-only | 1,000 genes |
| miRNA | biểu hiện miRNA, chọn theo variance train-only | 1,881 miRNAs |
| CNV | trạng thái gene categorical `0/1/2` | 2,000 genes |
| Labels | thời gian, event, cancer type, split | 5 cột |

`availability.parquet` có các cột `mRNA_available`, `miRNA_available`, `CNV_available`; missing cả modality được biểu diễn bằng input zero tại batch. Clinical luôn có mặt.

## Hình dạng dữ liệu

### Labels

Ví dụ từ `data/reference/clinical_snapshot/labels.tsv` (snapshot clinical; dataset 4M dùng cùng ý nghĩa cột):

```tsv
submitter_id    project_id  time               event  group
TCGA-3B-A9HI    SARC        4.167123287671233  0      val
TCGA-3B-A9HJ    SARC        3.024657534246576  0      train
TCGA-3B-A9HL    SARC        1.641095890410959  1      train
```

- `submitter_id`: patient identifier để join tất cả modality.
- `project_id`: cancer type, ví dụ `SARC`, `BRCA`, `LUAD`.
- `time`: số năm quan sát, kiểu float.
- `event`: `1` = death; `0` = censored/alive at last follow-up.
- `group`: split đã cố định: `train`, `val`, `test`.

### Clinical

Thứ tự cột cố định:

```text
[project_id, gender, race, prior_treatment, prior_malignancy,
 synchronous_malignancy, treatments_pharmaceutical_treatment_or_therapy,
 treatments_radiation_treatment_or_therapy, tumor_stage, age_at_diagnosis]
```

Ví dụ vector đã mã hoá của một bệnh nhân trong local clinical snapshot:

```text
[24, 1, 6, 0, 0, 0, 1, 1, 19, 0.72696435]
```

Chín giá trị đầu là category code; giá trị cuối là tuổi đã scale bằng thống kê của train. Cardinality embedding lần lượt là:

```text
[33, 2, 8, 3, 3, 3, 3, 3, 20]
```

Các missing category được giữ như một level riêng; tuổi thiếu được median-impute từ train. Cần fit encoder/imputer/scaler chỉ trên `train` để tránh leakage.

### Omics

Các bảng parquet có dạng `patient × feature`:

```text
mRNA.parquet : 11,081 × 1,000   # ví dụ cột: KRT5, KRT6A, KRT14, ...
miRNA.parquet: 11,081 × 1,881   # ví dụ cột: MIMAT0000266, ...
CNV.parquet  : 11,081 × 2,000   # mỗi ô thuộc {0, 1, 2}
```

Với mRNA/miRNA: median-impute và scale bằng train, sau đó chọn top variance **trên train**. Với CNV: không coi ba state là biến continuous; state được đưa qua embedding riêng cho từng gene.

## Luồng phương pháp

```text
patient-aligned modalities + labels
          │
          ├─ split cố định theo bệnh nhân: train / val / test
          ├─ fit preprocessing chỉ trên train
          ├─ ClinicalNet, mRNA-Net, miRNA-Net, CNV-Net
          │       mỗi encoder → vector 512 chiều
          ├─ element-wise maximum fusion → vector 512 chiều
          └─ survival head → 30 conditional survival probabilities q₁…q₃₀
                                      │
                                      └─ S(t)=∏ₖ₌₁ᵗ qₖ
```

ClinicalNet dùng embedding cho 9 biến categorical, cộng tuổi, rồi MLP. mRNA và miRNA dùng MLP riêng. CNV dùng 2-dimensional embedding cho mỗi trong 2,000 trạng thái gene rồi MLP. Các MLP dùng ReLU, dropout và batch normalization theo implementation MultiSurv.

Fusion chính là element-wise max, không phải concat:

\[
z_j = \max(z_j^{clinical}, z_j^{mRNA}, z_j^{miRNA}, z_j^{CNV})
\]

Nó giữ output 512 chiều và bám sát baseline paper. Gated/attention fusion là thí nghiệm mở rộng, không phải baseline so sánh chính.

## Survival loss và censoring

Head xuất `q_j`, xác suất có điều kiện sống qua khoảng năm `j`. Xác suất sống tích luỹ là:

\[
S(t_j)=\prod_{k=1}^{j}q_k
\]

Loss là discrete-time negative log-likelihood từ `vendor/multisurv/src/loss.py`:

- Death tại khoảng `j`: tối ưu xác suất sống qua các khoảng trước và xảy ra event ở `j`.
- Censored tại thời điểm `c`: chỉ nhận credit sống tới `c`; không có penalty đòi mô hình dự báo death sau `c`.
- Mốc đầu ra là 30 yearly intervals. Đuôi sau thời gian follow-up có ít bệnh nhân at risk phải được diễn giải thận trọng.

## Training và selection

1. Dùng `train` để fit preprocessing và tối ưu NLL.
2. Theo dõi NLL ở `val`; early stopping và checkpoint selection chỉ dựa vào validation.
3. Chạy test đúng một lần bằng checkpoint đã chọn.
4. Báo cáo pooled và theo `project_id`; cancer type ít bệnh nhân/death sẽ không có estimate ổn định.

Không đánh giá theo training loss, không chọn epoch dựa vào test C-index, và không re-fit preprocessing trên toàn bộ cohort trước test.

## Đánh giá và khoảng tin cậy

Notebook báo cáo trên test:

| Chỉ số | Ý nghĩa | Tốt hơn |
|---|---|---|
| Ctd (adjusted Antolini) | discrimination của survival curve có xét censoring | cao hơn |
| IBS (IPCW/KM) | sai số xác suất survival tích hợp theo thời gian | thấp hơn |
| INBLL (IPCW/KM) | negative binomial log-likelihood tích hợp | thấp hơn |

CI 95% của các chỉ số được tạo bằng patient-level bootstrap (mặc định 1,000 replicate). Với từng cancer type, notebook chặn những nhóm quá nhỏ (ít hơn 20 bệnh nhân hoặc 5 deaths) và hiển thị `NaN` thay vì tạo CI thiếu ý nghĩa.

Artifacts được lưu trong thư mục output Kaggle:

```text
test_metrics_by_cancer_with_95CI.csv
survival_predictions_test.csv
xai_modality_ablation_95CI.csv
xai_clinical_permutation_95CI.csv
xai_top_mRNA_integrated_gradients.csv
xai_top_miRNA_integrated_gradients.csv
xai_top_CNV_permutation.csv
xai_summary.png
```

## XAI: cách đọc kết quả

- **Modality ablation:** bỏ một representation sau encoder rồi đo `ΔCtd`, `ΔIBS`, `ΔINBLL`, với bootstrap 95% CI. `ΔCtd` âm khi bỏ modality nghĩa là modality đó đang đóng góp cho discrimination.
- **Clinical permutation:** shuffle một feature giữa bệnh nhân test. `mean_abs_delta_5y_risk` lớn nghĩa là prediction risk 5 năm nhạy với feature đó. Cột `risk_lo/risk_hi` và `Ctd_lo/Ctd_hi` là empirical 95% interval qua các permutation.
- **mRNA/miRNA:** Integrated Gradients của predicted death risk 5 năm. `mean_signed_IG` dương/âm chỉ hướng cục bộ trong thang đã chuẩn hoá; `mean_abs_IG` dùng để rank.
- **CNV:** dùng permutation thay vì gradient vì CNV là categorical embedding (`0/1/2`).

Đây là model attribution trên held-out test, **không phải** kết luận nhân quả hoặc biomarker lâm sàng. Các gene/miRNA tương quan cao có thể chia nhỏ attribution; cần external cohort, kiểm định sinh học và phân tích confounding trước khi diễn giải khoa học.

## Kiểm tra trước khi tin kết quả

- Tất cả bảng phải cùng patient index và không duplicate patient.
- `event` nhị phân, `time > 0`, không có survival label trong features.
- Số feature strict đúng `1000 / 1881 / 2000`; CNV chỉ có `{0,1,2}`.
- Feature selection, imputation, scaling chỉ fit trên train.
- Báo cáo số deaths và số cặp comparable cùng C-index/CI theo cancer type.
- Chỉ diễn giải xác suất tại những mốc có đủ follow-up và số người at risk.
