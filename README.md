# OSCAR

OSCAR dự đoán đường cong sống còn toàn bộ từ bốn nguồn dữ liệu TCGA: clinical, mRNA, miRNA và CNV. Run chính dùng bốn encoder chuyên biệt, masked scalar gated fusion và kết hợp đường cong của neural head với Random Survival Forest. Thiết kế, phạm vi đánh giá và các bảng kết quả được trình bày trong [báo cáo](report/paper1.pdf).

## Bắt đầu

- [Notebook chính có kết quả đã lưu](notebooks/oscar_official.ipynb) ghi lại quy trình chọn encoder, fusion và trọng số blend trên validation.
- [Danh mục notebook và hướng dẫn Kaggle](notebooks/README.md) mô tả input, checkpoint và output của từng thí nghiệm.
- [Nguồn dữ liệu](data/README.md) ghi rõ dataset và hợp đồng đầu vào.
- [CSV kết quả pooled](report/model_metrics_pooled_comparison.csv) ghi nguồn, seed, giao thức và loại thống kê. Ctd test của blend là 0.811899, so với 0.811694 của RSF trên cùng embedding, trung bình ba seed.

## Phát triển và kiểm tra

Dùng Python 3.12 cho môi trường local.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,graph,report,inference]'
python -m pytest
python scripts/build_results.py
python scripts/build_official_notebook.py
```

Trình tạo kết quả đọc các bảng đã lưu trong notebook. Trình tạo notebook xuất bản chạy mới tại `artifacts/oscar_official.ipynb`, đóng gói mã từ `src/multisurv4/` để có thể chạy độc lập trên Kaggle. Lưu các dự đoán, checkpoint và manifest mới ngoài thư mục notebook.

## Cấu trúc

```text
src/multisurv4/     Dataset, encoder, fusion, survival head, loss, metrics, training
notebooks/         Run chính, EDA, baseline, ablation và imputation
scripts/           Tạo notebook và bảng kết quả
services/inference/ FastAPI cho checkpoint OSCAR đã chọn
report/            LaTeX, PDF, hình trong báo cáo và bảng pooled
data/              Hướng dẫn dataset và snapshot tham chiếu
docs/              Ghi chú phương pháp và hình dùng cho thuyết trình
tests/             Kiểm thử CPU với dữ liệu tổng hợp
vendor/multisurv/   Mã MultiSurv upstream và giấy phép MIT đi kèm
```

Xem [hướng dẫn inference](services/inference/README.md) để nạp checkpoint và [hướng dẫn biên dịch](report/README.md) để tạo PDF. Các thí nghiệm dùng một split TCGA cố định và phục vụ nghiên cứu.
