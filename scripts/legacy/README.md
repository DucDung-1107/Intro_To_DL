# Công cụ của các thí nghiệm trước

- `download_tcga_raw.py` tải dữ liệu theo manifest GDC lịch sử. Khi cần chạy, cài `requests` và đặt `OSCAR_LEGACY_DATA_ROOT` để chọn đích. Manifest upstream nằm trong `vendor/multisurv/data/`.
- `interfusion_v3_complete_evaluation.py` là đoạn đánh giá dành cho kernel đang chạy notebook InterFusion v3. Run hiện tại dùng notebook v5 trong `notebooks/ablations/`.
