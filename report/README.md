# Báo cáo OSCAR

[Đọc PDF](paper1.pdf) · [Nguồn LaTeX](paper1.tex)

Phần kết quả và ablation trình bày bốn bảng theo số liệu do nhóm cung cấp: so sánh mô hình, encoder, fusion và prediction head. Các bảng này được viết trực tiếp trong `paper1.tex`. Các file kết quả lịch sử và script `scripts/build_results.py` không tạo lại các bảng này.

Biên dịch từ thư mục `report` bằng XeLaTeX và BibTeX:

```sh
xelatex -interaction=nonstopmode -halt-on-error paper1.tex
bibtex paper1
xelatex -interaction=nonstopmode -halt-on-error paper1.tex
xelatex -interaction=nonstopmode -halt-on-error paper1.tex
```

Cần MiKTeX hoặc TeX Live, các package được khai báo trong nguồn và font Times New Roman.
