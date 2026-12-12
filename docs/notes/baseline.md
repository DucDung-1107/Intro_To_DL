Đầu vào của một bệnh nhân
Clinical · mRNA · miRNA · CNV

Clinical encoder
MLP
Thông tin lâm sàng


mRNA encoder
MLP
Biểu hiện gene


miRNA encoder
MLP
Biểu hiện microRNA


CNV encoder
MLP
Biến đổi số bản sao gene




Multimodal fusion
Kết hợp 4 vector đặc trưng thành vector 512 chiều
MultiSurv gốc dùng element-wise maximum


Discrete-time survival head
30 xác suất sống còn có điều kiện


Đầu ra: survival curve \(S(t)\)
Xác suất sống sót theo thời gian, tối đa 30 năm


Mỗi encoder omics/clinical trong MultiSurv dùng mạng fully connected (MLP), với ReLU, dropout và batch normalization; các biểu diễn đầu ra có 512 chiều. Fusion gốc lấy giá trị lớn nhất theo từng chiều giữa các modality. Survival head dự đoán xác suất sống có điều kiện theo từng khoảng thời gian, rồi lấy tích lũy để tạo đường cong sống còn. 

Scientific Reports
+1



3. Xử lý từng dataset cụ thể
Trong repo chính thức, tác giả có các notebook tiền xử lý riêng cho Clinical, omics và WSI. Mã nguồn cũng xác nhận kích thước đầu vào của các encoder mRNA, miRNA và CNV. 

GitHub
+2



Dataset	Dữ liệu gốc	Cách xử lý theo MultiSurv	Đầu vào mô hình
Clinical	Đặc trưng lâm sàng và nhân khẩu học	Xử lý missing, mã hóa biến phân loại, chuẩn hóa biến liên tục khi phù hợp	Clinical vector
mRNA	RNA-seq, biểu hiện gene	Dùng FPKM-UQ; chọn 1.000 gene có phương sai cao	1.000 features
miRNA	MicroRNA expression	Dùng dữ liệu RPM; chọn đặc trưng có phương sai cao	1.881 features
CNV	Copy number của gene	Dữ liệu gene-level, giá trị −1/0/1; chọn đặc trưng gene	2.000 features
Các kích thước đầu vào trong bảng là cấu hình của paper, không phải giới hạn bắt buộc đối với dataset của bạn. 

GitHub
+2



3.1. Clinical
Đây là modality đặc biệt quan trọng vì chứa thông tin trực tiếp về tiên lượng, chẳng hạn tuổi lúc chẩn đoán và giai đoạn ung thư.
Các bước:
1. Chuẩn hóa patient ID và loại các bản ghi không thể xác định đúng bệnh nhân.
2. Chọn các biến lâm sàng phù hợp; xử lý biến liên tục và biến phân loại theo đúng kiểu dữ liệu.
3. Xử lý missing values: median cho biến liên tục, category riêng cho biến phân loại.
4. Tách riêng các cột dùng làm nhãn survival, không đưa chúng vào feature encoder.
Lưu ý: OS time, vital status và các biến được suy ra trực tiếp từ kết quả sống còn phải nằm ở nhánh nhãn, không nằm trong Clinical input. Nếu đưa chúng vào encoder, mô hình có thể bị target leakage và cho kết quả đánh giá giả tạo.
3.2. mRNA
mRNA có số chiều lớn, nên MultiSurv chọn 1.000 gene có phương sai cao để giảm chi phí tính toán. Phương sai cao ở đây có nghĩa là mức biểu hiện khác nhau đáng kể giữa các bệnh nhân, không đồng nghĩa với gene đó chắc chắn liên quan đến sống còn. 

GitHub
+1



Pipeline đề xuất:
- Đọc và kiểm tra bảng gene expression.
- Đảm bảo các giá trị được xử lý đúng theo định dạng dữ liệu gốc.
- Lọc gene có phương sai cao, chỉ fit phép chọn gene trên training set.
- Chuẩn hóa feature bằng thống kê tính từ training set.
- Đưa vector gene vào mRNA MLP.
Không nên mặc định áp dụng log-transform cho mọi bảng. Cần kiểm tra trước xem dữ liệu là raw counts, FPKM-UQ hay đã được biến đổi.
3.3. miRNA
miRNA là một modality độc lập với mRNA, dù cả hai đều mô tả biểu hiện phân tử. MultiSurv dùng 1.881 đặc trưng miRNA sau tiền xử lý. 

GitHub
+1



Bạn nên:
- Xác định chính xác bảng chứa RPM hay read counts.
- Xử lý các miRNA có giá trị thiếu hoặc không biến thiên.
- Chọn feature theo phương sai trên training set.
- Chuẩn hóa riêng cho miRNA.
- Dùng encoder riêng, không gộp miRNA vào mRNA ngay từ đầu.
Lý do là mRNA và miRNA có cấu trúc đặc trưng và phân phối dữ liệu khác nhau. Encoder riêng cho phép mô hình học cách biểu diễn thích hợp cho từng modality.
3.4. CNV
Trong dữ liệu MultiSurv, CNV được biểu diễn ở cấp gene; giá trị \(-1, 0, 1\) tương ứng với mất bản sao, trung tính và tăng bản sao. Bảng gốc có gần 20.000 gene mã hóa protein. 

GitHub
+1



Với loại dữ liệu này:
- Kiểm tra gene và patient ID, chuyển đúng chiều bảng thành bệnh nhân × gene.
- Giữ nguyên ý nghĩa của các giá trị −1/0/1; không coi đây là biến liên tục thông thường mà không cân nhắc.
- Lọc gene biến thiên trên training set.
- Đưa dữ liệu vào CNV encoder riêng.
Không cần tạo ảnh CNV hoặc dùng CNN chỉ để xử lý bảng gene-level. MLP là baseline phù hợp và bám sát paper.
4. Vấn đề quan trọng nhất: ghép 4 dataset thành một cohort
Bốn file riêng biệt không có nghĩa là bốn bộ bệnh nhân độc lập. Chúng là bốn modality của cùng một bệnh nhân, và phải ghép theo ID bệnh nhân.
Bước 1 — Chuẩn hóa patient ID
Dùng barcode TCGA tương ứng với cấp bệnh nhân, ví dụ TCGA-XX-YYYY; kiểm tra các mẫu trùng hoặc nhiều mẫu từ cùng một bệnh nhân.

Bước 2 — Tạo cohort chung
Ghép Clinical, mRNA, miRNA, CNV theo patient ID. Giữ lại những bệnh nhân có nhãn survival hợp lệ và xác định rõ modality nào bị thiếu.

Bước 3 — Tạo nhãn survival
Thời gian theo dõi \(T\) và biến sự kiện \(\delta\): bệnh nhân tử vong có \(\delta=1\), bệnh nhân còn sống hoặc bị censor có \(\delta=0\), theo định nghĩa endpoint đã chọn.

Bước 4 — Chia tập dữ liệu
Chia train/validation/test ở cấp bệnh nhân trước khi fit imputer, scaler, feature selector hoặc các bước học từ dữ liệu.

Điểm cần kiểm tra trước khi train là bốn bảng có thực sự bao phủ cùng một cohort hay không. Theo repo MultiSurv, các modality omics có số lượng file và cách tổ chức khác nhau; đặc biệt, CNV được tải theo từng loại ung thư, còn clinical là bảng tổng hợp. Vì vậy, không nên ghép theo thứ tự hàng hoặc giả định rằng số dòng của bốn file phải bằng nhau. 

GitHub
+1



Nếu một bệnh nhân thiếu hoàn toàn một modality, MultiSurv cho phép thay modality đó bằng vector zero trong batch và học từ các modality còn lại. Đây là cách xử lý đầu vào thiếu, không phải lý do để bỏ qua việc kiểm tra chất lượng dữ liệu. 

Scientific Reports
+1



5. Architecture tôi khuyên bạn triển khai
Với đúng 4 modality đã chốt và mục tiêu dự đoán survival tới 30 năm, tôi khuyên triển khai MultiSurv-4M làm baseline chính trước, sau đó thử nghiệm kiến trúc fusion cải tiến.









A. Clinical encoder
Input: các đặc trưng lâm sàng đã xử lý missing.
MLP → BatchNorm → ReLU → Dropout → vector 512 chiều.












B. mRNA encoder
Input: 1.000 gene features theo cấu hình paper.
MLP riêng → vector 512 chiều.












C. miRNA encoder
Input: 1.881 miRNA features.
MLP riêng → vector 512 chiều.












D. CNV encoder
Input: 2.000 gene-level CNV features.
MLP riêng → vector 512 chiều.



Fusion: nên dùng gì?
Có hai hướng nên so sánh.
Baseline — MultiSurv Max Fusion
\[
z_k=\max(z_k^{clinical},z_k^{mRNA},
z_k^{miRNA},z_k^{CNV})
\]

- Giữ nguyên cách fusion của paper.
- Vector fusion vẫn có 512 chiều.
- Dễ đối chiếu kết quả với công trình gốc.
Phương án cải tiến — Adaptive Gated Fusion
Đề xuất của tôi, không phải kiến trúc gốc của MultiSurv.
Mỗi encoder tạo vector \(z_m\), sau đó một mạng gating học trọng số modality:
\[
\alpha_m=\operatorname{softmax}(g(z_1,\ldots,z_4))
\]

\[
z_{\mathrm{fused}}=\sum_{m=1}^{4}\alpha_m z_m
\]

- Học cách điều chỉnh đóng góp của từng modality.
- Có tiềm năng hữu ích khi modality có chất lượng hoặc độ sẵn có khác nhau.
- Cần ablation để chứng minh tốt hơn Max Fusion; không mặc định rằng attention hay gating sẽ thắng.

Tôi sẽ không bắt đầu bằng Transformer đa phương thức quá phức tạp. Với dữ liệu TCGA dạng bảng, nên có baseline đơn giản, kiểm soát overfitting và chứng minh được lợi ích của từng thành phần trước.
6. Training pipeline cho survival prediction
Đây là pipeline end-to-end tôi đề xuất.
#chatgpt-mermaid-_r_jf_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_jf_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_jf_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_jf_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-_r_jf_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-_r_jf_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_jf_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_jf_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_jf_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_jf_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_jf_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_jf_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_jf_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_jf_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-_r_jf_ p{margin:0;}#chatgpt-mermaid-_r_jf_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_jf_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_jf_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_jf_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_jf_ .label text,#chatgpt-mermaid-_r_jf_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_jf_ .node rect,#chatgpt-mermaid-_r_jf_ .node circle,#chatgpt-mermaid-_r_jf_ .node ellipse,#chatgpt-mermaid-_r_jf_ .node polygon,#chatgpt-mermaid-_r_jf_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-_r_jf_ .rough-node .label text,#chatgpt-mermaid-_r_jf_ .node .label text,#chatgpt-mermaid-_r_jf_ .image-shape .label,#chatgpt-mermaid-_r_jf_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_jf_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_jf_ .rough-node .label,#chatgpt-mermaid-_r_jf_ .node .label,#chatgpt-mermaid-_r_jf_ .image-shape .label,#chatgpt-mermaid-_r_jf_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_jf_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_jf_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_jf_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-_r_jf_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-_r_jf_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-_r_jf_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_jf_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-_r_jf_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_jf_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-_r_jf_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-_r_jf_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_jf_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-_r_jf_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_jf_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-_r_jf_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_jf_ .icon-shape,#chatgpt-mermaid-_r_jf_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-_r_jf_ .icon-shape p,#chatgpt-mermaid-_r_jf_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-_r_jf_ .icon-shape .label rect,#chatgpt-mermaid-_r_jf_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-_r_jf_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_jf_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_jf_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_jf_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_jf_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_jf_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_jf_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_jf_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_jf_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_jf_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_jf_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_jf_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_jf_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_jf_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_jf_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_jf_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_jf_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_jf_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_jf_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_jf_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_jf_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_jf_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_jf_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_jf_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-_r_jf_ .node rect,#chatgpt-mermaid-_r_jf_ .node circle,#chatgpt-mermaid-_r_jf_ .node ellipse,#chatgpt-mermaid-_r_jf_ .node polygon,#chatgpt-mermaid-_r_jf_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_jf_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_jf_ .node.mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_jf_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_jf_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-_r_jf_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Clinical + mRNA + miRNA +CNVPatient ID alignmentSurvival labels: time, eventPatient-level train / val / testsplitTrain-only preprocessing andfeature selectionFour modality-specific MLPencodersMax Fusion baseline / GatedFusionSurvival prediction head: 30intervalsCensoring-aware discrete-timesurvival lossValidation and hyperparameterselectionFinal test evaluation: C-index,IBS, calibration





6.1. Survival head và nhãn censoring
Giả sử chia thời gian theo các khoảng một năm. Với mỗi bệnh nhân, mô hình dự đoán xác suất sống có điều kiện \(q_j\) tại khoảng \(j\). Khi đó:
\[
S(t_j)=\prod_{k=1}^{j}q_k
\]

Trong đó \(S(t_j)\) là xác suất bệnh nhân sống vượt qua thời điểm \(t_j\).
Với bệnh nhân tử vong tại khoảng \(j\), likelihood cần tính xác suất sống qua các khoảng trước đó và xảy ra sự kiện trong khoảng \(j\). Với bệnh nhân bị censor tại khoảng \(j\), chỉ tính xác suất sống đến thời điểm censor; không được coi họ là đã tử vong.
Dùng negative log-likelihood tương ứng làm loss chính. Có thể tham khảo implementation và công thức trong mã nguồn MultiSurv. 

GitHub
+2



Một lưu ý về mục tiêu 30 năm: mô hình có thể xuất ra 30 năm dự đoán, nhưng không có nghĩa là dữ liệu đủ để xác nhận độ chính xác trong toàn bộ 30 năm. Nếu theo dõi thực tế ngắn hơn, phần đuôi đường cong có thể thiếu độ tin cậy. Cần báo cáo số bệnh nhân còn trong vùng theo dõi và đánh giá tại các mốc thời gian có đủ dữ liệu.
6.2. Cấu hình khởi đầu
Thành phần	Cấu hình đề xuất
Framework	PyTorch
Encoder	4 MLP riêng biệt
Hidden representation	512 chiều/modality theo MultiSurv
Fusion	Element-wise max trước, gated fusion sau
Output	30 khoảng thời gian nếu dữ liệu hỗ trợ
Regularization	Dropout, weight decay, early stopping
Optimizer	AdamW, điều chỉnh learning rate trên validation
Metrics	Time-dependent C-index, IBS, calibration
Đây là cấu hình khởi đầu, không phải hyperparameter tối ưu đã được xác nhận trên dataset của bạn.
7. Thí nghiệm nào cần chạy để có kết quả nghiên cứu tốt?
Không chỉ train một mô hình 4 modality. Bạn nên có ablation study để trả lời được liệu từng modality có thực sự đóng góp.
Experiment	Input	Mục đích
E1	Clinical	Baseline lâm sàng
E2	mRNA	Đo khả năng dự báo từ gene expression
E3	miRNA	Đo đóng góp riêng của miRNA
E4	CNV	Đo đóng góp riêng của CNV
E5	Clinical + mRNA	Baseline đa phương thức quan trọng
E6	Cả 4 modality	Mô hình chính
E7	Cả 4 + Max Fusion vs Gated Fusion	Kiểm tra cải tiến kiến trúc
E8	Cả 4, mô phỏng thiếu modality	Kiểm tra độ bền khi thiếu dữ liệu
Ngoài ra, so sánh với Cox proportional hazards, Random Survival Forest và một baseline deep survival như DeepSurv hoặc DeepHit. Đây là các phương pháp đã được MultiSurv sử dụng trong so sánh thực nghiệm. 

Scientific Reports
+1



Đánh giá bằng:
- Time-dependent C-index: khả năng xếp hạng nguy cơ theo thời gian, càng cao càng tốt.
- Integrated Brier Score (IBS): chất lượng dự đoán xác suất sống còn, càng thấp càng tốt.
- Calibration: xác suất dự đoán có phù hợp với tỷ lệ sống quan sát được không.
- Kaplan–Meier và log-rank: đánh giá khả năng phân tầng nhóm nguy cơ, nhưng không thay thế các metric survival trên test set.
Chia dữ liệu theo bệnh nhân và cố định test set trước khi thử nghiệm. Nếu làm pan-cancer, nên kiểm soát mất cân bằng giữa các loại ung thư và báo cáo cả kết quả tổng thể lẫn kết quả theo cancer type.
8. Có nên dùng pretrained model không?
Với bốn modality hiện tại, bạn không cần pretrained model để bắt đầu. MultiSurv học các encoder clinical và omics từ dữ liệu TCGA; pretrained ImageNet chỉ được sử dụng cho encoder WSI, modality mà bạn đã loại khỏi mô hình chính. 

Scientific Reports
+1



Bạn có thể nghiên cứu pretrained omics encoder hoặc biểu diễn sinh học có sẵn về sau, nhưng cần chứng minh lợi ích so với MLP được train end-to-end trên đúng cohort của bạn. Pretrained model không tự giải quyết được thiếu nhãn, censoring, leakage hoặc lệch phân phối giữa các cohort.