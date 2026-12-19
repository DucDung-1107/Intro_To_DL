# Báo cáo OSCAR

[Đọc PDF](paper1.pdf) · [Nguồn LaTeX](paper1.tex) · [CSV đối chiếu](model_metrics_pooled_comparison.csv)

## Tạo lại báo cáo

Chạy từ thư mục gốc với Python 3.11–3.13, pandas và lxml. Để biên dịch PDF cần XeLaTeX, BibTeX, latexmk và Times New Roman.

```sh
python -m pip install 'pandas==2.2.3' 'lxml>=5'
python scripts/build_results.py
cd report
latexmk -xelatex -interaction=nonstopmode -halt-on-error paper1.tex
```

Script đọc các output đã lưu, tạo lại CSV, [các dòng bảng chính](main_results.tex) và 8 ảnh PNG trong [figures/notebook](figures/notebook). Script không huấn luyện hay thực thi notebook. Phần trình bày, hai bảng ablation và phụ lục nằm trong `paper1.tex`. Khi thay output cần rà lại các bảng này và phần nhận xét. PDF dùng cả hai thư mục `figure/` và `figures/`.

## Đọc bảng

Bảng 3 có 58 dòng trên hai trang. Chữ đậm chỉ số tốt nhất trong từng nhóm A–G trước khi làm tròn. Trong nhóm G, INBLL giữ sáu chữ số thập phân để phân biệt 0,438861 và 0,438905. Bảng 4 so sánh encoder với hard max. Bảng 5 so sánh ba chiến lược huấn luyện trong InterFusion v5. Số liệu theo seed, bootstrap và tái tạo bằng MIMIR nằm ở phụ lục.

CSV có 92 dòng. Dùng `protocol`, `model`, `input_modalities`, `statistic` và `seed` để xác định một cấu hình. Không tính trung bình chung các dòng từng seed và dòng tổng hợp của chúng. Hai checkpoint neural trong benchmark cây trùng với InterFusion v5 nên bảng chính chỉ liệt kê một lần. Bốn cấu hình thay một encoder và một đối chứng được trình bày cùng cấu hình kết hợp ở Bảng 4.

| Nguồn | Số dòng CSV | Cách diễn giải |
|---|---:|---|
| saved_notebook_output | 72 | Output lưu tại đường dẫn trong `source_notebook`, có cả từng seed lẫn trung bình |
| user_supplied_table | 8 | Sáu late fusion và hai cấu hình của thí nghiệm DACMVA do nhóm cung cấp |
| paper_and_author_csv | 9 | Ctd, IBS từ bảng 1–2 của [MultiSurv](https://www.nature.com/articles/s41598-021-92799-4), kèm C-index, INBLL và khoảng tin cậy từ [CSV của tác giả](../vendor/multisurv/figures_and_tables/results.csv) |
| author_csv_only | 3 | Cox-Time, MTLR và Nnet-survival chỉ xuất hiện trong file kết quả của tác giả |

Các dòng ngoài nhóm dùng `source_file` và `input_modalities`. Không điền cỡ mẫu của nhóm vào các dòng công bố. Các cột `C_native` và `IBS_annual` của nhóm cây được lưu riêng. Ô trống là số liệu không có trong bảng tương ứng.

## Đối chiếu 12 notebook

Chỉ số cell và output dưới đây tính từ 0, bên trong [notebooks](../notebooks).

| Notebook | Bằng chứng dùng trong báo cáo |
|---|---|
| analysis/cohort_eda | Phân bố bệnh nhân, kiểm duyệt và thiếu modality |
| baselines/Train_MultiSurv_Paper_Faithful | Cell 5, biểu đồ max và thay đổi rủi ro tại cell 11 output 0 |
| baselines/cox | Cell 2, Cox PH và Elastic Net Cox |
| ablations/interfusion | Cell 4, bảng pooled, gate tại output 4, audit tại 6, 9, 12 |
| ablations/encoders | Cell 21 và 23, biểu đồ huấn luyện tại 18/0 và audit tại 22/0 |
| baselines/survival_trees_reference | Cell 22, biểu đồ hoán vị tại 27/3 |
| baselines/survival_trees_mimir | Cell 16, giao thức v4.2 |
| imputation/mimir | Đánh giá tái tạo trên validation |
| oscar_official | Cell 28–29, ba head trên embedding đã chọn |
| ablations/late_fusion | Không lưu output, dùng bảng nhóm cung cấp |
| imputation/dacmva | Không lưu output, dùng bảng nhóm cung cấp |
| baselines/cox_mimir | Không lưu output, chưa báo điểm |

Biểu đồ của các mô hình tham chiếu đo các phép can thiệp khác nhau. Không có biểu đồ đóng góp từng modality cho OSCAR blend cuối trong output đã lưu.

## Dữ liệu

Đã đối chiếu sáu bảng Parquet của [TCGA đã xử lý, phiên bản 1](https://www.kaggle.com/datasets/nguyenducdung1107/introdl-processed-comparable-tcga/versions/1) với [nhãn gốc MultiSurv](../vendor/multisurv/data/labels.tsv) theo ID. Cả sáu bảng có cùng 11.081 bệnh nhân, khớp loại ung thư, event và split. Chênh lệch tuyệt đối lớn nhất của thời gian theo dõi dưới 4 × 10⁻¹⁵ năm. Có 8.128 người đủ bốn đầu vào. Kiểm tra này không chứng minh toàn bộ tiền xử lý giống bài báo. Cấu hình bốn đầu vào được công bố dùng DNAm thay cho CNV của nhóm.

SHA-256 của tên cột theo thứ tự, nối bằng ký tự xuống dòng, giúp kiểm tra thứ tự gene trước khi dùng graph hoặc metadata.

- mRNA `7662456886db0d2b6cc5c5fd0d2c91f387a24dbbc33a851fca609d83727e3c32`
- CNV `429faf88f8e97f1af9e21da7073f767ed2b58ce645c59adcac63737485975b93`
