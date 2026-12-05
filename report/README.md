# Hai bản báo cáo để so sánh

PR này giữ hai lựa chọn để nhóm xem và quyết định bố cục, chưa thay thế bản chính bằng bản tái cấu trúc.

| Bản | Nguồn LaTeX | PDF | Khác biệt chính |
|---|---|---|---|
| Bản giữ bố cục hiện tại | [paper.tex](paper.tex) | [paper.pdf](paper.pdf) | Hoàn thiện Background, Preliminaries và Conclusion theo cấu trúc hiện có; sửa đường gạch trên bìa. |
| Bản tái cấu trúc | [paper1.tex](paper1.tex) | [paper1.pdf](paper1.pdf) | Gộp hai phần kiến thức nền, đơn giản hóa cấp đầu mục, hợp nhất phần định nghĩa discrete-time và rút Conclusion thành hai đoạn định tính. |

## Phạm vi thay đổi

- Bản `paper` giữ cách sắp xếp section hiện tại. Conclusion có số liệu và chi tiết thực nghiệm.
- Bản `paper1` giữ nguyên nội dung Abstract, Introduction, Related Work, Datasets và Methodology của các thành viên khác; Related Work chỉ thay cấp đầu mục, Datasets đổi tên đầu mục. Các định nghĩa và giải thích nền tảng được di chuyển/gộp, giữ hình và trích dẫn.
- Problem Formulation trong `paper1` nhận phần discrete-time từ Preliminaries, phân biệt xác suất điều kiện thật với ước lượng và tránh lặp công thức. Một câu về quy kết hiệu quả fusion được làm rõ: cùng mục tiêu dự đoán chưa đủ để cô lập tác dụng của fusion nếu điều kiện huấn luyện/đánh giá khác nhau.
- Conclusion của `paper1` bỏ trị số metric, số seed/mốc đánh giá và một số chi tiết lựa chọn candidate, giữ các phát hiện chính và giới hạn suy luận. Chi tiết thí nghiệm sẽ được trình bày ở phần kết quả do thành viên phụ trách bổ sung.
- Results và Ablation Studies vẫn là hai section riêng; không thêm Discussion. Các section đang trống được giữ để thành viên phụ trách làm tiếp.
- Logo SOICT được cắt phần nền trắng dư khi đặt trong LaTeX để không che đường gạch bìa; file ảnh nguồn không bị sửa.

## Bố cục của paper1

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

## Biên dịch và chỉnh sửa tiếp

Chạy từ thư mục `report` để các đường dẫn hình và bibliography được giữ đúng:

```sh
tectonic paper.tex
tectonic paper1.tex
```

Cả hai bản dùng chung `references.bib`, `figure/` và `figures/`. Nhánh XeTeX/Tectonic của preamble dùng Times New Roman, nên cần font đó trên máy build. Hai PDF đi kèm đã được biên dịch bằng Tectonic và kiểm tra hình thức; tương ứng 29 và 27 trang ở lượt build này.

Các file phụ LaTeX, log, preview và dữ liệu kiểm tra tạm đã được loại khỏi version control; chúng có thể tạo lại khi build. Nguồn notebook, bảng kết quả và hình gốc vẫn được giữ. Các skill và ghi chú làm việc riêng được giữ local, không nằm trong PR.

Đây là PR bàn giao phần viết và phương án bố cục để nhóm so sánh, không phải tuyên bố toàn bài đã hoàn tất để nộp hội nghị.
