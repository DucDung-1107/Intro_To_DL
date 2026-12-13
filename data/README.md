# Dữ liệu TCGA dùng trong OSCAR

Nguồn cho run chính là [introdl-processed-comparable-tcga](https://www.kaggle.com/datasets/nguyenducdung1107/introdl-processed-comparable-tcga). Gắn dataset vào notebook Kaggle hoặc tải về và đặt trong `data/processed/`. Thư mục `multisurv_paper_compatible/full_dataset/` cần có sáu bảng:

- `clinical.parquet` (10 cột), `mRNA.parquet` (1.000), `miRNA.parquet` (1.881), `CNV.parquet` (2.000).
- `labels.parquet` với thời gian theo dõi theo năm, event, loại ung thư và split.
- `availability.parquet` với mặt nạ assay theo bệnh nhân.

Run chính dùng 8.880 bệnh nhân train, 1.109 validation và 1.092 test. Dùng patient ID để đối chiếu tất cả bảng và giữ thứ tự cột theo dataset. CNV đã tiền xử lý dùng ba mã 0/1/2. [Snapshot clinical tham chiếu](reference/clinical_snapshot/) có nhãn và manifest. Tải dataset Kaggle để chạy mô hình bốn modality.

Các notebook sử dụng checkpoint ngoài repo nêu rõ định dạng ở [danh mục notebook](../notebooks/README.md). Dữ liệu tải về, cache, checkpoint và dự đoán theo bệnh nhân được lưu ngoài Git. Giữ manifest, cấu hình và mã phiên bản khi trao đổi kết quả giữa các thành viên.
