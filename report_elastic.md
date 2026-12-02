# Báo cáo đọc kết quả `introdl-elastic.ipynb`

## Phạm vi và nguồn bằng chứng

Báo cáo này dựa trên **code và output đã được lưu trong notebook** `src/introdl-elastic.ipynb`, không phải một lần chạy lại. Lần chạy dùng dữ liệu `multisurv_paper_compatible` trên Kaggle, `RUN_MODE='paper_strict'`, GPU CUDA và ghi rõ `deviations: none`. Do đó các kết quả dưới đây là kết quả của split đã lưu, không phải ước lượng từ mô tả thuật toán.

Điểm cần làm rõ ngay từ đầu: tiêu đề notebook nói đến ba *phương pháp*, nhưng chỉ có hai **model dự báo cá thể** để benchmark bằng C-index/Ctd/IBS/INBLL:

| Phương pháp | Vai trò đúng | Có survival prediction theo từng bệnh nhân? | Có metric dự báo test? |
|---|---|---:|---:|
| Cox proportional hazards (Cox PH) | Model hồi quy nguy cơ chuẩn | Có | Có |
| Elastic Net Cox | Model Cox có regularization L1/L2 | Có | Có |
| Kaplan–Meier (KM) | Ước lượng sống sót không tham số cho **một nhóm** | Không | Không, theo cùng nghĩa với hai model trên |

Vì vậy, gọi đây là benchmark “3 model” là không chính xác. KM là kiểm tra mô tả và kiểm tra khả năng phân tầng nguy cơ của hai model Cox, không phải đối thủ dự báo thứ ba.

## Dữ liệu, split và tiền xử lý thực tế

| Split | Số bệnh nhân | Số tử vong |
|---|---:|---:|
| Train | 8,880 | 2,850 |
| Validation | 1,109 | 398 |
| Test | 1,092 | 354 |
| Tổng | 11,081 | 3,602 |

Các modality có đủ số cột theo contract của notebook: clinical 10, mRNA 1,000, miRNA 1,881, CNV 2,000. Coverage theo output là clinical 100.0%, mRNA 86.54%, miRNA 78.02%, CNV 98.39%. CNV có ba mức `0, 1, 2`, nên notebook dùng nhánh CNV categorical; không có fallback “adapted replication”.

Các biến đổi đều fit trên train trước rồi mới áp dụng cho validation/test, là điểm làm đúng và tránh leakage trực tiếp:

* Clinical: 9 biến phân loại one-hot (bỏ một mức tham chiếu) và age Min–Max scaled theo train.
* Cox PH: clinical cộng 20 principal components không giám sát cho từng modality mRNA/miRNA/CNV (tối đa 60 PC omics).
* Elastic Net Cox: clinical cộng 100 feature có variance cao nhất **mỗi** modality, chọn từ train; tất cả feature được chuẩn hoá theo train. Với 69 dummy clinical + age và 300 omics features, mô hình có 370 covariates.

## Kết quả benchmark dự báo

### Validation: dùng để chọn Elastic Net

| Model | C-index | Ctd | IBS | INBLL | Ghi chú |
|---|---:|---:|---:|---:|---|
| Cox PH | 0.7690 | 0.7688 | 0.1466 | 0.4498 | Không tune hyperparameter thực chất, ngoại trừ ridge dự phòng khi không hội tụ |
| Elastic Net Cox, alpha được chọn | 0.7730 | 0.7729 | 0.1388 | 0.4278 | `alpha=0.00835`, `l1_ratio=0.5`, chọn theo validation Ctd; IBS là tie-break |

Diễn giải: Elastic Net tốt hơn Cox trên validation, nhưng chênh Ctd chỉ khoảng **0.0041**. Đây là tín hiệu nhỏ, không phải một chiến thắng dứt khoát.

### Test pooled: kết quả giữ lại để báo cáo

`C-index` và `Ctd` càng cao càng tốt; `IBS` và `INBLL` càng thấp càng tốt. Khoảng dưới là bootstrap 95% CI mà notebook tính với 1,000 bootstrap resamples.

| Model | C-index (95% CI) | Ctd (95% CI) | IBS (95% CI) | INBLL (95% CI) |
|---|---:|---:|---:|---:|
| Cox PH | 0.7945 (0.7719–0.8155) | 0.7943 (0.7721–0.8156) | 0.1430 (0.1308–0.1584) | 0.4367 (0.4038–0.4768) |
| Elastic Net Cox | **0.8000 (0.7774–0.8215)** | **0.7999 (0.7776–0.8215)** | **0.1419 (0.1314–0.1563)** | **0.4334 (0.4072–0.4677)** |
| Elastic Net − Cox PH | +0.0055 | +0.0056 | −0.0011 | −0.0033 |

### Kết luận benchmark có thể bảo vệ được

Elastic Net Cox đứng đầu theo cả bốn point estimate trên test pooled, nhưng lợi ích là **rất nhỏ**: khoảng 0.006 ở các metric discrimination và 0.001–0.003 ở các metric prediction-error. Tất cả CI theo model đều chồng lấp đáng kể. Notebook không tính bootstrap **paired difference** (CI/p-value cho chênh lệch giữa hai model), nên không được kết luận rằng Elastic Net “có ý nghĩa thống kê cao hơn” Cox PH. Câu kết luận chuẩn là: *Elastic Net có lợi thế thực nghiệm nhỏ trên split này; bằng chứng hiện có chưa đủ để khẳng định ưu thế ổn định.*

Không nên so sánh trực tiếp score validation và test để kết luận test “tốt hơn”: hai split có case mix/censoring khác nhau; không có CI cho chênh lệch validation–test.

Notebook còn tạo `full_test_metrics_by_model_and_cancer_95CI.csv` cho từng cancer type khi có ít nhất 20 test patients và 2 deaths, nhưng bảng đầy đủ đó không được nhúng trong output notebook. Vì vậy không nên bịa kết quả per-cancer trong báo cáo này; cần lấy CSV sinh ra ở `/kaggle/working/multisurv_classical_survival_baselines/` nếu muốn kết luận độ ổn định theo cancer.

## Kaplan–Meier: kết quả và ý nghĩa đúng

KM ở đây chạy theo hai cách:

1. Vẽ test survival curve cho tối đa 12 cancer type đủ điều kiện (`n >= 30`, deaths `>= 5`) và chạy multigroup log-rank test.
2. Với **mỗi model Cox**, dùng median của rủi ro 1 năm trên train để chia test thành high/low risk, sau đó vẽ KM và làm log-rank test.

Kết quả đã lưu cho phân tầng risk:

| Model tạo risk score | Ngưỡng risk 1 năm từ train | High risk test | Low risk test | Log-rank p hiển thị |
|---|---:|---:|---:|---:|
| Cox PH | 0.07880 | 544 | 548 | 0.0 |
| Elastic Net Cox | 0.08439 | 540 | 552 | 0.0 |

Hai nhóm có kích thước gần cân bằng và output cho thấy tách survival rất mạnh. Tuy nhiên `0.0` là kết quả định dạng số thực khi p rất nhỏ/underflow, **không phải xác suất đúng bằng 0**. KM + log-rank ở đây chứng minh phân tách nhóm trên test, nhưng không đo calibration, không tạo dự báo cho từng bệnh nhân, và không thay thế Ctd/IBS/INBLL.

## Đánh giá từng phương pháp

### 1. Cox PH

**Cách hoạt động trong notebook.** Cox giả định log-hazard là tổ hợp tuyến tính của covariates và hazard ratio không đổi theo thời gian. Để xử lý omics, notebook nén mỗi modality thành 20 PC không giám sát, sau đó fit Cox trên clinical + PC.

**Điểm mạnh.**

* Dễ diễn giải: coefficient là log-hazard ratio; notebook xuất bảng coefficient/inference và biểu đồ 20 coefficient lớn nhất.
* Giảm chiều mạnh, chỉ dùng PC omics thay vì hàng nghìn gene; với 2,850 events train đây là một baseline ổn định, rẻ và hợp lý.
* Có kiểm tra proportional-hazards trên train. Trong 15 biến có p nhỏ nhất, p nhỏ nhất là 0.00388 (CNV_PC8), nhưng q BH-FDR nhỏ nhất hiển thị là 0.25210; không có vi phạm còn ý nghĩa sau hiệu chỉnh đa kiểm định trong phần output hiển thị.
* Test pooled tốt: Ctd 0.7943 và IBS 0.1430.

**Điểm yếu và vì sao có thể kém Elastic Net.**

* PCA tối ưu theo variance, không tối ưu theo survival. Một signal prognostic yếu nhưng variance thấp có thể bị bỏ; ngược lại PC variance cao có thể không liên quan outcome.
* Chỉ 20 PC/modality là bottleneck cố định. Nếu gene/miRNA/CNV có effect sparse ở feature gốc hoặc pattern phi tuyến/tương tác, chúng có thể bị pha loãng khi nén.
* Các PC khó diễn giải sinh học; một coefficient của `mRNA_PC18` không trả lời gene nào tác động.
* Model không có tương tác, nonlinear effect (ví dụ age) hay time-varying coefficient. PH test không thấy bằng chứng FDR-significant không đồng nghĩa giả định PH là đúng.

**Fail case kinh điển.**

* Hazard ratio đổi theo thời gian (đường survival cắt nhau, hiệu quả điều trị chỉ xuất hiện muộn); Cox PH có thể cho estimate trung bình sai định hướng theo thời điểm.
* Subtype biomarker mang effect chỉ trong một cancer type hoặc chỉ khi đi cùng mutation/treatment khác: linear additive PC Cox bỏ qua interaction.
* Signal nằm trong vài gene/miRNA low-variance: PCA có thể loại hoàn toàn dù chúng prognostic.
* External cohort khác assay/platform hoặc mix cancer khác: PC axes học từ train không còn tương ứng, performance suy giảm.

### 2. Elastic Net Cox

**Cách hoạt động trong notebook.** Mô hình giữ 100 feature variance cao cho từng modality, chuẩn hoá, rồi fit Cox với `l1_ratio=0.5`. Nó thử 10 alpha từ 0.003 đến 0.3 và chọn `alpha=0.00835` bằng Ctd validation (IBS tie-break).

**Điểm mạnh.**

* Retain feature-level information nhiều hơn PCA, nên có thể giữ signal prognostic không trùng với hướng variance lớn nhất.
* L1/L2 giảm overfit và đối phó correlation tốt hơn Cox không regularize; L2 đặc biệt hữu ích vì omics có collinearity mạnh.
* Tune alpha hoàn toàn trên validation, test không dùng để chọn alpha.
* Đạt point estimate tốt nhất trong benchmark: Ctd 0.7999, IBS 0.1419.

**Cảnh báo quan trọng từ output.**

* Model được chọn báo `nonzero_coefficients = 370`, đúng bằng số feature đầu vào suy ra. Tức tại alpha chọn, L1 **không loại hẳn biến nào**; nó đang hoạt động gần với ridge/shrinkage hơn là một sparse gene selector. Không nên mô tả 370 feature còn lại là “biomarker được chọn”.
* Output in nhiều `LinAlgWarning: Ill-conditioned matrix ... result may not be accurate` khi fit đường alpha. Đây là dấu hiệu matrix thiết kế rất collinear/gần suy biến. L2 giúp fit chạy xong, nhưng inference và độ ổn định coefficient phải được thận trọng.
* Variance screen 100 feature/modality vẫn không dùng outcome, nên có thể bỏ prognostic marker có variance thấp. Nó cũng đặt quota bằng nhau cho mRNA, miRNA, CNV dù signal thực có thể không cân bằng.

**Vì sao lợi thế vẫn rất nhỏ / có thể fail.**

* Nếu true signal chủ yếu là clinical hoặc là các risk differences theo cancer type, thêm feature omics chỉ cải thiện rất ít; kết quả +0.0056 Ctd phù hợp kịch bản này.
* Elastic Net không tạo nonlinear effect hay interaction; regularization không sửa được sai specification của Cox PH.
* Alpha được chọn từ một validation split có thể nhạy với sample/censoring. Với 10 thử nghiệm, chênh validation nhỏ dễ phản ánh biến động chọn hyperparameter.
* Feature selection dựa trên variance làm fail với sparse, low-variance biomarkers. L1 cũng có tính không ổn định: với các feature tương quan cao, model thường chọn/chia weight theo nhóm tùy sample.
* Khi áp dụng cohort mới, scaling, batch effects, gene ID mapping, tỷ lệ missing modality hoặc treatment distribution thay đổi, 300 omics feature gốc dễ dịch phân phối hơn PC/clinical và performance có thể rơi rõ.

### 3. Kaplan–Meier

**Cách hoạt động trong notebook.** KM chỉ ước lượng survival empirical theo thời gian từ patients trong một group, có censoring. Nó không dùng covariates để huấn luyện risk function.

**Điểm mạnh.**

* Non-parametric, minh bạch, không cần giả định PH.
* Rất phù hợp để trực quan hoá khác biệt survival theo cancer type hoặc high/low risk group; log-rank là kiểm định chuẩn cho khác biệt curve.
* Trong notebook, ngưỡng risk được định nghĩa trên train chứ không dùng test median — đây là thiết kế đánh giá đúng, tránh chọn ngưỡng theo test.

**Hạn chế/fail case.**

* Không thể dự báo survival riêng cho một bệnh nhân mới mà không biết họ thuộc group nào; không có coefficient, risk score hoặc ranking cá thể.
* Không điều chỉnh confounding. Khác biệt curve giữa cancer types có thể phản ánh stage, age, treatment và composition chứ không phải effect riêng một variable.
* Curve rất nhiễu ở tail khi number-at-risk nhỏ; censoring nặng hoặc informative censoring làm diễn giải sai.
* Log-rank mạnh nhất khi proportional hazards. Nếu curve cắt nhau hoặc khác biệt xuất hiện muộn, log-rank có thể không phát hiện hoặc che mất pattern lâm sàng quan trọng.
* Khi high/low group được tạo từ chính model đang đánh giá, KM là kiểm tra discrimination trực quan, không phải external validation độc lập của model.

## Rủi ro diễn giải chung của benchmark

1. **Cancer type là một predictor.** `project_id` được one-hot trong cả hai model. Pooled Ctd xấp xỉ 0.80 có thể phản ánh một phần lớn khác biệt tiên lượng giữa các loại ung thư. Nó không trả lời mô hình generalize được sang cancer type chưa thấy hay có hiệu năng tương tự trong từng cancer type.
2. **Missing modality không có indicator riêng.** Notebook zero-fills modality bị thiếu/absent. Với mRNA coverage 86.5% và miRNA 78.0%, “missing” có thể bị lẫn với giá trị 0 hợp lệ sau scaling, và mechanism missingness có thể tự mang tín hiệu outcome.
3. **Bootstrap CI chưa phải so sánh paired.** CI theo từng model không kiểm định trực tiếp chênh lệch. Cần lưu prediction của hai model rồi bootstrap bệnh nhân theo cặp để lấy CI của `Elastic Net − Cox PH`.
4. **Không có đánh giá calibration.** IBS/INBLL là proper scoring rules hữu ích, nhưng báo cáo chưa có calibration-at-1/3/5-year, calibration slope hay external validation. Cần các kiểm tra này trước khi nói đến ứng dụng lâm sàng.
5. **Không có external validation hoặc nested CV.** Kết quả là internal hold-out result của một split. Chưa biết độ ổn định qua seed, theo từng cancer, hay qua dataset/platform khác.

## Khuyến nghị báo cáo và bước tiếp theo

* Trong báo cáo chính, đặt Cox PH và Elastic Net Cox trong bảng benchmark; đặt KM ở phần “risk-stratification visualization”, không xếp cùng hàng như model thứ ba.
* Viết kết luận cân bằng: Elastic Net là model có point estimate tốt nhất nhưng cải thiện rất nhỏ và chưa có paired-difference CI.
* Trích xuất CSV per-cancer đã sinh ra để báo cáo median/range performance, cancer nào fail do ít events, và cancer nào Elastic Net thực sự hơn Cox. Không nên chỉ báo pooled score.
* Tạo bootstrap paired difference cho Ctd, IBS, INBLL; lặp lại nhiều split/seed hoặc nested CV để đánh giá lựa chọn alpha.
* Thêm clinical-only, omics-only, và ablation từng modality để xác định gain đến từ đâu; thêm missingness indicators hoặc mô hình hoá missing modalities rõ ràng.
* Trước dùng clinical, kiểm tra calibration theo horizon, subgroup fairness/transportability và external cohort.

## Các artefact notebook dự kiến sinh ra

Nếu lấy được thư mục output từ Kaggle, các file cần đọc tiếp là:

* `full_test_metrics_by_model_and_cancer_95CI.csv` — metric pooled và per-cancer.
* `Cox_PH_test_predictions_all_patients.csv`, `Elastic_Net_Cox_test_predictions_all_patients.csv` — prediction để làm paired bootstrap/calibration.
* `elastic_net_cox_validation_path.csv` — toàn bộ alpha path, không chỉ alpha thắng.
* `coxph_coefficients_and_inference.csv`, `coxph_proportional_hazards_test.csv`, `elastic_net_cox_coefficients.csv` — diễn giải coefficient và kiểm tra ổn định.
* `test_km_by_cancer_type.png`, `test_risk_stratification_all_models.png`, `test_risk_stratification_statistics.csv` — hình/ số liệu KM.

