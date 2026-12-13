# Notebook và thí nghiệm

- [OSCAR chính](oscar_official.ipynb) chứa run ba seed dùng trong báo cáo. Gắn dataset TCGA đã xử lý vào Kaggle. Xem phần cấu hình đầu notebook và đặt `SMOKE_TEST=True` để kiểm tra với tập nhỏ. Notebook tạo checkpoint và bảng kết quả dưới `/kaggle/working/mosaic_encoder_ablation`.
- [EDA](analysis/cohort_eda.ipynb) mô tả endpoint, censoring, phân bố loại ung thư và độ đầy đủ assay. Các phần đầu dùng dữ liệu thô TCGA, phần omics dùng dataset đã xử lý.
- [MultiSurv paper-faithful](baselines/Train_MultiSurv_Paper_Faithful.ipynb) train baseline bốn modality với max fusion. Tên file giữ theo tên artifact Kaggle mà các notebook sau tìm kiếm.
- [Cox PH và Elastic Net Cox](baselines/cox.ipynb) huấn luyện baseline cổ điển trên split cố định. [Cox + MIMIR](baselines/cox_mimir.ipynb) là thiết kế mở rộng chưa có output thực nghiệm trong bản lưu.
- [RSF/GBSA tham chiếu](baselines/survival_trees_reference.ipynb) và [RSF/GBSA v4.2 với MIMIR](baselines/survival_trees_mimir.ipynb) giữ riêng hai giao thức. Cấu hình đầu notebook chỉ đến nguồn baseline, InterFusion và các checkpoint `baseline.pt`, `interfusion_finetuned.pt`. Nhánh v4.2 cần thêm thư mục artifact MIMIR.
- [Encoder ablation E0–E5](ablations/encoders.ipynb) thay từng encoder và giữ masked hard max. [InterFusion v5](ablations/interfusion.ipynb) cần notebook baseline paper-faithful. [Late fusion](ablations/late_fusion.ipynb) thử các phép gộp có trong bảng kết quả dự án.
- [MIMIR](imputation/mimir.ipynb) huấn luyện imputer và xuất thư mục `artifact/`. [DACMVA](imputation/dacmva.ipynb) là kịch bản CNV→mRNA riêng.

Các bản có output giữ nguyên bằng chứng của run đã lưu, kể cả đường dẫn Kaggle và tên artifact lịch sử trong cell. Khi gắn input trên Kaggle, chọn đúng artifact theo cấu hình. Để chỉnh mã chung, sửa package trong `src/multisurv4/` rồi dùng `python scripts/build_official_notebook.py` để tạo notebook mới. Bản tạo mới đọc được `OSCAR_DATA` (đường dẫn tới `full_dataset`) và `OSCAR_RUN_DIR` (thư mục output). Khi chạy local, mở kernel từ gốc repo để dùng các đường dẫn mặc định. Mặc định bản tạo mới huấn luyện lại. Chỉ bật `REUSE_COMPLETED_RUNS` khi resume đúng cùng dữ liệu, mã và cấu hình.

Nếu dùng bản InterFusion từ repo để chạy các notebook cây, đặt `interfusion_notebook` trong cấu hình thành đường dẫn tới `ablations/interfusion.ipynb` sau khi mount. Tên `introdl-interfusion.ipynb` trong cấu hình cũ là tên của bản đã xuất trên Kaggle. Tương tự, trỏ các cấu hình checkpoint và MIMIR artifact tới những bản đã xuất từ đúng split.
