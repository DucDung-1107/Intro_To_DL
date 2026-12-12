# Báo cáo OSCAR

Nguồn LaTeX duy nhất là `paper1.tex`; PDF tương ứng là `paper1.pdf`.

## Bố cục

1. Introduction
2. Related Work
3. Background and Preliminaries
4. Problem Formulation
5. Datasets and Exploratory Analysis
6. Methodology
7. Experimental Setup
8. Results
9. Ablation Studies
10. Conclusion

## Biên dịch

Chạy từ thư mục `report` để các đường dẫn hình và bibliography được giữ đúng:

```sh
tectonic paper1.tex
```

Báo cáo dùng chung `references.bib`, `figure/` và `figures/`. Nhánh XeTeX/Tectonic của preamble dùng Times New Roman, nên cần font đó trên máy build.

Các file phụ LaTeX, log, preview và dữ liệu kiểm tra tạm đã được loại khỏi version control; chúng có thể tạo lại khi build. Nguồn notebook, bảng kết quả và hình gốc vẫn được giữ. Các skill và ghi chú làm việc riêng được giữ local, không nằm trong PR.

Báo cáo dùng kết quả đã lưu trong [notebook chính](../notebooks/oscar_official.ipynb). Các thí nghiệm encoder, fusion và imputation được trình bày theo giao thức riêng. Bảng `model_metrics_pooled_comparison.csv` ghi nguồn, giao thức và loại thống kê cho từng dòng. Chạy `python scripts/build_results.py` từ thư mục gốc của repo để tạo lại bảng (cần pandas và lxml).
