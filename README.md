# Nhận dạng hoạt động người đa phương thức trên MMAct

## Tóm tắt

Hệ thống Nhận dạng hoạt động người (Human Activity Recognition, HAR) được trình bày trong tài liệu này tích hợp ba nguồn dữ liệu: video RGB, chuỗi khung xương (skeleton) và tín hiệu quán tính (IMU). Các encoder đơn phương thức trích xuất đặc trưng thời gian; feature-level FTMT fusion học cách kết hợp chúng. Hệ thống bao gồm EDA, xử lý dữ liệu, huấn luyện, benchmark và continuous inference.

## 1. Giới thiệu

Nhận dạng hoạt động từ một phương thức đơn lẻ thường gặp giới hạn do hiện tượng che khuất, nhiễu quan sát hoặc tín hiệu không đủ phân biệt giữa các lớp. Hệ thống khảo sát khả năng bổ trợ giữa ba phương thức:
- **RGB:** Cung cấp thông tin ngoại quan và bối cảnh cảnh quay.
- **Skeleton:** Mô tả cấu trúc khớp và chuyển động cơ thể.
- **IMU:** Ghi nhận tín hiệu gia tốc đeo trên cơ thể.

Mục tiêu của hệ thống là xây dựng pipeline thực nghiệm từ manifest dữ liệu, EDA, huấn luyện encoder từng phương thức đến feature-level fusion và continuous inference. Các benchmark clip-level được báo cáo theo từng protocol và modality.

## 2. Kiến trúc hệ thống

![Sơ đồ kiến trúc tổng thể](docs/system_architecture.png)

Kiến trúc hệ thống bao gồm ba encoder (RGB, IMU, Skeleton) trích xuất đặc trưng thời gian. FTMT căn chỉnh và kết hợp đặc trưng trước các prediction head. Continuous decoder làm mượt dự đoán theo thời gian, áp dụng hậu xử lý frame/segment và tạo các phân đoạn hành động; các bước hậu xử lý này không phải modality voting. Nhánh motion energy từ Skeleton có thể tạo boundary proposals hỗ trợ phân đoạn.

**Biểu diễn toán học của kiến trúc:**

Với mỗi phương thức $m \in \mathcal{M}=\{RGB, Skeleton, IMU\}$, encoder $f_m$ trích xuất đặc trưng thời gian $h_m=f_m(x_m;\theta_m)$. FTMT căn chỉnh và kết hợp các đặc trưng khả dụng trước prediction head:
$$ z = g(\{h_m\}_{m\in\mathcal{M}_{avail}}), \qquad P(y\mid x)=\text{Softmax}(q(z)) $$
Trong đó, $g$ là hierarchical feature-fusion module, $q$ là prediction head, và $C=35$ là số lớp hoạt động. Continuous decoder xử lý các dự đoán theo timeline; frame/segment voting nếu dùng thuộc bước hậu xử lý thời gian, không phải modality fusion.

## 3. Dữ liệu và thiết lập chia tập

### Cách thức thu thập và đồng bộ dữ liệu

![Sơ đồ thu thập dữ liệu đa phương thức](<docs/Collect Data.png>)

Hệ thống thiết kế quy trình thu thập dữ liệu tham chiếu bao gồm: ghi video RGB (và depth nếu thiết bị hỗ trợ), trích xuất skeleton từ video, đồng thời ghi nhận tín hiệu accelerometer/gyroscope trên smartwatch. Các luồng dữ liệu được đồng bộ bằng timestamp và lưu thành các session đa phương thức. Hệ thống không ghép nối theo số thứ tự frame/sample do camera và IMU có tần số lấy mẫu khác nhau. Mỗi session lưu trữ chung subject/session ID và một bộ nhãn hoạt động; các annotation start/end/label được gắn trên timeline chung để tạo nhãn tương ứng cho từng phương thức.

Quy trình này được thiết kế cho các phiên ghi dữ liệu mới, trong khi các benchmark hiện tại sử dụng dữ liệu MMAct có sẵn. Repository xử lý dữ liệu từ manifest mà không điều khiển trực tiếp camera hay smartwatch. Cụ thể, `scripts/02_process_data.py` đọc manifest train/val, chuẩn hóa skeleton từ pose JSON, làm sạch và resample IMU về 50 Hz từ `acc_watch_clip`, đồng thời kiểm tra hoặc trích xuất 16 frame RGB kích thước 112×112.

### 3.1 Các lớp hoạt động

Thí nghiệm sử dụng 35 lớp, bao gồm 32 lớp hoạt động của MMAct và 3 lớp mở rộng: `carrying_heavy`, `carrying_light`, `setting_down`.

### 3.2 Sáu protocol train/val

| Protocol | Cách chia |
| :--- | :--- |
| `x_scene` | Giữ nguyên train/val từ split nguồn cross-scene |
| `x_view` | Giữ nguyên train/val từ split nguồn cross-view |
| `x_sub_scene` | Fold đầu tiên của `StratifiedGroupKFold` 5-fold; group `(subject, scene)` |
| `x_sub_view` | Fold đầu tiên của `StratifiedGroupKFold` 5-fold; group `(subject, cam)` |
| `x_session_scene` | Fold đầu tiên của `StratifiedGroupKFold` 5-fold; group `(subject, scene, session)` |
| `x_session_view` | Fold đầu tiên của `StratifiedGroupKFold` 5-fold; group `(subject, cam, session)` |

Mỗi protocol ghi manifest riêng cho RGB, skeleton và IMU, không yêu cầu một clip phải có đủ cả ba phương thức. Đối với IMU, nhiều camera có thể trỏ tới cùng một physical event: hệ thống thực hiện dedupe event, ưu tiên val khi event xuất hiện ở cả hai phía, và IMU manifest không có cột camera. Split nguồn cross-scene được giữ nguyên như hiện có.

Đối với bốn protocol dẫn xuất, hệ thống sử dụng `class_id` để stratify, bật shuffle và dùng seed 42; fold đầu tiên là validation, bốn fold còn lại là train. Việc group theo tuple không đồng nghĩa với subject-disjoint, do subject có thể xuất hiện ở cả train và validation nếu các tuple group khác nhau.

Kết quả audit của các manifest hiện tại chỉ ra rằng không phải tất cả protocol đều subject/event-independent. Với hai protocol nhóm theo subject+scene hoặc subject+camera, có 13 subject chung giữa train và validation; với hai protocol session, có 20 subject chung. Audit camera-based ghi nhận 4.744 event overlap ở `x_sub_view` và 4.109 ở `x_session_view`. Các con số này phản ánh đặc điểm của manifest snapshot hiện có; tên protocol không tự bảo đảm độc lập theo subject hay sự kiện vật lý.

### 3.2.1 Benchmark trên untrimmed x-session

Benchmark continuous dùng toàn bộ recording trong `data/processed/MMAct/continuous`, không dùng start/end của từng action để tạo input. Cửa sổ 5 giây trượt mỗi 0,5 giây được tạo theo timeline; 8 token trong mỗi cửa sổ nhận nhãn theo thời lượng overlap. Nhãn `background` có ID 35; annotation không ánh xạ hoặc token xung đột được mask bằng `-100`. Train/validation được giữ theo `source_split` và kiểm tra không trùng nhóm `(subject, scene, session)`. IMU validity-mask được cắt theo sampling rate của IMU; cửa sổ không có mask đầy đủ hoặc không có token hợp lệ bị loại. Summary của lần tạo manifest trước ghi nhận 233.608 train và 109.928 validation windows trên 463/234 session đủ modality; 9 session thiếu IMU bị bỏ qua. Các số này chưa được xác minh lại sau cleanup output. Đây là protocol `x_session_untrimmed`, không thay thế hoặc khẳng định tương đương sáu protocol trimmed ở trên. Manifest cũ tại `untrimmed_windows/x_session` được giữ nguyên nhưng là bản tạo trước khi sửa cách căn chỉnh IMU mask; các lệnh bên dưới dùng manifest đã căn chỉnh tại `untrimmed_windows/x_session_untrimmed`.

```bash
# Chỉ chạy 2 lệnh đầu nếu recording chưa được chuẩn bị.
python scripts/13_prepare_untrimmed_continuous.py --split train
python scripts/13_prepare_untrimmed_continuous.py --split val
python scripts/14_prepare_untrimmed_windows.py \
  --output-root data/processed/MMAct/untrimmed_windows/x_session_untrimmed_boundary_v2 \
  --window-sec 5 --step-sec 0.5 --tokens 8
python scripts/15_train_untrimmed_modalities.py \
  --manifest-dir data/processed/MMAct/untrimmed_windows/x_session_untrimmed_boundary_v2 \
  --modalities skeleton imu --seeds 42 43 44 \
  --batch-size 256 --num-workers 8 --device cuda:0
python scripts/15_train_untrimmed_modalities.py \
  --manifest-dir data/processed/MMAct/untrimmed_windows/x_session_untrimmed_boundary_v2 \
  --modalities rgb --seeds 42 43 44 \
  --batch-size 8 --num-workers 4 --epochs 20 --device cuda:0 --share-rgb-loader
python scripts/16_run_untrimmed_fusion_benchmark.py \
  --manifest-dir data/processed/MMAct/untrimmed_windows/x_session_untrimmed_boundary_v2 \
  --seeds 42 43 44 --batch-size 32 --device cuda:0
```

Manifest chỉ lưu chỉ mục thời gian và đường dẫn tới recording gốc; RGB frame, skeleton và IMU được đọc/cắt theo cửa sổ khi cần, không materialize các crop RGB hàng loạt. Lệnh RGB `--share-rgb-loader` giữ một bộ dataset/DataLoader cho cả ba seed, tránh dựng lại manifest và loader; các frame MP4 vẫn được đọc trong từng epoch. RGB untrimmed mặc định chạy tối đa 20 epoch (có thể override bằng `--epochs`); chỉ đánh giá validation sau train, bỏ lượt đánh giá lại toàn bộ train để tránh một lần decode video dư thừa. Trainer modality dùng `configs/classes_mmact_continuous.yaml` (35 action classes + background); benchmark feature-fusion dùng token labels từ cùng manifest. Kết quả mới được lưu trong `outputs/runs/untrimmed_x_session_fusion/untrimmed_fusion_results.csv`. Các output thí nghiệm cũ đã được dọn theo yêu cầu (chỉ giữ `outputs/eda`); bảng kết quả lịch sử trong tài liệu không còn checkpoint đi kèm.

### 3.3 Phân phối lớp

Quá trình EDA thực hiện trên toàn bộ train+val của `x_sub_scene` (được tạo từ hợp nhất hai split nguồn trimmed). Dữ liệu ghi nhận 27.527 clip RGB/Skeleton và 8.679 sự kiện IMU sau khi deduplicate. Cả ba phương thức đều có đủ 35 lớp. RGB/Skeleton có từ 356–1.257 mẫu mỗi lớp; IMU có 100–388 sự kiện mỗi lớp. Do phân phối lớp chưa cân bằng hoàn toàn, hệ thống báo cáo song song macro-F1 và accuracy.

Biểu đồ phân phối lớp ba phương thức và thống kê JSON được lưu trong `outputs/eda/`: [all_stats.json](outputs/eda/all_stats.json), [skeleton/stats.json](outputs/eda/skeleton/stats.json), [imu/stats.json](outputs/eda/imu/stats.json) và [rgb/stats.json](outputs/eda/rgb/stats.json).

## 4. Phân tích dữ liệu khám phá (EDA)

Quá trình EDA thực hiện trên **toàn bộ train+val rows** của `x_sub_scene`; class distribution và thống kê độ dài manifest sử dụng toàn bộ các dòng. Các phép đọc dữ liệu nhị phân, metadata video và quality check sử dụng mẫu con theo giới hạn của từng EDA module.

| Modality | Dòng manifest | Chi tiết độ dài/metadata | Kiểm tra chất lượng mẫu |
| :--- | ---: | :--- | :--- |
| Skeleton | 27.527 | Độ dài 22–1.544 frame; trung vị 183, trung bình 213,3; 300 chuỗi dùng cho joint stats | 196/200 hợp lệ (98%); 4 mẫu toàn 0, không thiếu file, sai shape hoặc NaN |
| IMU | 8.679 | 500 chuỗi: 109–1.372 điểm, trung vị 312, trung bình 351,6; giả định 50 Hz | 300/300 hợp lệ (100%), không thiếu file, sai shape, NaN hoặc quá ngắn |
| RGB | 27.527 | 200 video metadata thành công; 1920×1080, FPS trung bình 29,968; thời lượng trung bình 6,95 giây (trung vị 5,74 giây) | 100/100 video mở và có frame (100%) |

IMU có ít dòng hơn RGB/Skeleton do quá trình event-level deduplication và các dòng không có đường dẫn IMU; mọi đường dẫn IMU có trong manifest đều tồn tại. Manifest audit được giữ ở trạng thái `INCOMPLETE` do lần tạo này không khẳng định upload đã hoàn tất. Các thống kê quality là kết quả trên mẫu, không phải bảo đảm chất lượng cho toàn bộ file.

EDA tạo ra JSON, biểu đồ phân phối lớp, độ dài chuỗi, chất lượng và mẫu trực quan cho từng phương thức, cùng biểu đồ lớp tổng hợp. Các quan sát chính bao gồm:
- **Skeleton:** 17 khớp COCO; phân vị độ dài manifest là 139–249 frame. Trong 300 chuỗi khảo sát, tọa độ chuẩn hóa có range khoảng -603 đến 503; 4/200 mẫu quality check có toàn bộ tọa độ bằng 0, cần được kiểm tra thêm.
- **IMU:** Thống kê kênh dùng 500 chuỗi ba trục `ax`, `ay`, `az`; độ dài trung bình 351,6 và trung vị 312 mẫu. Thời lượng 6,83 giây trung bình là ước tính theo giả định 50 Hz; feature set `gravity_jerk` tạo 10 kênh khi huấn luyện.
- **RGB:** Các video được lấy mẫu có độ phân giải 1920×1080, FPS 29,95–29,97 và thời lượng 1,77–22,32 giây; số frame thay đổi giữa các clip.
- **Untrimmed:** Lần kiểm kê ngày 2026-11-14 ghi nhận 706 video session (cam1: 234, cam2: 238, cam3: 234), 11.573 bản ghi sensor, 240 annotation và hai danh sách split train/val. Các định danh hiện có thuộc 20 subject, 3 camera, 4 scene và 3 session. Split x-session độc lập với x-scene/x-view trimmed; EDA hiện tại chưa phân tích annotation hoặc đặc trưng theo session của untrimmed recordings.

### 4.1 Phân phối lớp trên ba modality

Biểu đồ dưới đây so sánh số clip theo lớp trên toàn bộ manifest train+val. Do IMU được deduplicate theo sự kiện vật lý khi xây dựng dataset, biểu đồ phản ánh số dòng trong manifest chung, không phải số mẫu độc lập cuối cùng mà mỗi dataset loader đưa vào huấn luyện.

![Phân phối lớp trên RGB, Skeleton và IMU](<outputs/eda/combined/class_balance_3mod.png>)

### 4.2 Skeleton

Phân phối lớp Skeleton kế thừa cấu trúc mất cân bằng đã mô tả. Độ dài chuỗi thay đổi lớn giữa các clip; thống kê vị trí và độ tin cậy khớp giúp kiểm tra chất lượng keypoint, còn chuyển động trung bình theo lớp cho thấy mức độ động học khác nhau giữa các hoạt động.

![Phân phối lớp Skeleton](<outputs/eda/skeleton/class_distribution.png>)
![Độ dài chuỗi Skeleton](<outputs/eda/skeleton/sequence_length.png>)
![Thống kê tọa độ và độ tin cậy theo khớp](<outputs/eda/skeleton/joint_stats_heatmap.png>)
![Năng lượng chuyển động Skeleton theo lớp](<outputs/eda/skeleton/motion_energy_per_class.png>)
![Ví dụ chuỗi Skeleton](<outputs/eda/skeleton/sample_skeletons.png>)

### 4.3 IMU

Độ dài tín hiệu IMU phân tán quanh trung vị 312 mẫu. Phân phối từng kênh gia tốc và dạng sóng đại diện theo lớp được minh họa bên dưới; đây là tín hiệu thô ba trục, trước khi biến đổi thành feature set 10 kênh `gravity_jerk` sử dụng khi huấn luyện.

![Phân phối lớp IMU](<outputs/eda/imu/class_distribution.png>)
![Độ dài chuỗi IMU](<outputs/eda/imu/sequence_length.png>)
![Phân phối giá trị các kênh gia tốc IMU](<outputs/eda/imu/channel_stats.png>)
![Tín hiệu IMU đại diện theo lớp](<outputs/eda/imu/signals_per_class.png>)
![Thời lượng tín hiệu IMU](<outputs/eda/imu/duration_distribution.png>)

### 4.4 RGB

Video có tốc độ khung hình 29,95–29,97 FPS và cùng độ phân giải 1920×1080 trong mẫu khảo sát. Hình metadata mô tả độ dài/FPS/kích thước video; hình frame mẫu cung cấp kiểm tra trực quan về nội dung RGB được đưa vào pipeline.

![Phân phối lớp RGB](<outputs/eda/rgb/class_distribution.png>)
![Metadata video RGB](<outputs/eda/rgb/video_metadata.png>)
![Các frame RGB mẫu](<outputs/eda/rgb/sample_frames.png>)

## 5. Tiền xử lý và biểu diễn đầu vào

### 5.1 Skeleton

Skeleton sử dụng 17 keypoint COCO. Chuỗi được căn chỉnh theo root/hip và chuẩn hóa theo khoảng cách hai vai theo cấu hình; chuỗi thời gian được resample về 64 frame. Các stream có thể chứa tọa độ khớp cùng thông tin bone/motion, tùy kiến trúc được benchmark.

### 5.2 IMU

IMU dùng gia tốc watch, resample theo cấu hình 50 Hz. Feature set `gravity_jerk` bao gồm gia tốc XYZ, độ lớn gia tốc, thành phần động sau tách gravity và jerk, tổng cộng 10 kênh. Cấu hình cửa sổ mô hình là 250 điểm; chuẩn hóa sử dụng thống kê từ tập train.

### 5.3 RGB

RGB được đọc từ video, lấy mẫu frame và chuẩn hóa theo cấu hình data. Các kiến trúc video được benchmark trên clip RGB đã tiền xử lý.

## 6. Kết quả đơn modality và lựa chọn backbone

### 6.1 Thiết lập huấn luyện

Các mô hình được so sánh dựa trên Accuracy, Macro-F1 và Weighted-F1. Trong bảng benchmark, mỗi kiến trúc được đánh giá trên validation của từng protocol; số mẫu `N` là số validation rows của phương thức đó. Quy tắc chọn backbone tổng thể là Macro-F1 trung bình không trọng số qua sáu protocol. Các mô hình được đánh giá bằng validation, không phải test độc lập.

| Modality / backbone dùng tạo OOF | Cấu hình đầu vào và model | Epoch tối đa | Batch | Optimizer / LR | Workers / AMP | Regularization và lịch học | Early stopping |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| Skeleton `ctrgcn_head` (run lịch sử; checkpoint đã dọn) | 17 khớp, `rich`, 35 lớp; dropout 0,4; part-drop/drop-path 0,1; TF depth 2, heads 4 | 80 | 512 | AdamW / 0,001 | 16 / có | weight decay 0,0005; cosine warm-up 3 epoch; label smoothing 0,1; grad clip 3; EMA 0,999 | patience 15 |
| IMU `tcn` (run lịch sử; checkpoint đã dọn) | `gravity_jerk`, 10 kênh, 35 lớp | 100 | 256 | Adam / 0,001 | 16 / có | weight decay 0,0001; cosine scheduler | patience 10 |
| RGB `mc3_18` | pretrained video model, 35 lớp; dropout 0,3 | 25 | 8 | AdamW / 0,00005 | 4 / có | weight decay 0,05; cosine warm-up 1 epoch; label smoothing 0,1 | patience 8 |

Seed của benchmark/OOF là 42. Các run RGB đưa vào OOF được resume từ các checkpoint khác nhau; do đó, việc có cùng epoch cuối không đồng nghĩa với lịch sử optimizer giống nhau. Các cấu hình trong bảng là thiết lập tham chiếu của các run được chọn, không phải provenance đã xác minh cho mọi fold hoặc mọi run lịch sử.

| Môi trường quan sát | Cấu hình |
| :--- | :--- |
| GPU | NVIDIA A30, 24 GiB VRAM |
| CPU / RAM | 2 × Intel Xeon Silver 4210R, 20 cores / 40 threads; 125 GiB RAM |
| OS / Python | Debian 13, Linux kernel 6.12; Python 3.13.5 |
| Framework / CUDA | PyTorch 2.11.0+cu128; CUDA 12.8; cuDNN 9.19; driver 620.70.06 |

### 6.2 Backbone được chọn và lý do

| Modality | Macro-F1 trung bình cao nhất | Lựa chọn thực tế dùng tạo OOF | Lý do |
| :--- | :--- | :--- | :--- |
| Skeleton | `ctrgcn_head`: 0,8739 (2,49M params) | `ctrgcn_head` | Cao nhất trung bình và thắng 5/6 protocol; ST-GCN chỉ thắng `x_scene`. So với `ctrgcn`, tăng 0,0135 Macro-F1 với thêm 1,06M params. |
| IMU | `tcn`: 0,7729 (0,21M params) | `tcn` | Cao nhất trung bình và thắng 5/6 protocol; `inceptiontime` chỉ dẫn ở `x_sub_scene`. TCN đạt điểm trung bình cao với footprint 0,21M params. |
| RGB | `mvit_v2_s`: 0,8681 (34,26M params) | `mc3_18`: 0,8626 (11,51M params) | MViT cao hơn 0,0055 Macro-F1 nếu chỉ tối ưu điểm trung bình. MC3 được giữ trong OOF vì đứng top 3 ở cả sáu protocol với khoảng 66,4% ít tham số hơn; đây là đánh đổi chất lượng/kích thước. |

Macro-F1 là tiêu chí so sánh chính do phân phối lớp không cân bằng. Bảng dưới ghi lại metric validation của đúng các checkpoint đã dùng tạo OOF:

| Protocol | Skeleton `ctrgcn_head` (A/M/W) | IMU `tcn` (A/M/W) | RGB `mc3_18` (A/M/W) |
| :--- | :--- | :--- | :--- |
| `x_scene` | 0,8482 / 0,8467 / 0,8515 | 0,7216 / 0,7251 / 0,7215 | 0,7989 / 0,7960 / 0,7969 |
| `x_view` | 0,7849 / 0,7495 / 0,7735 | 0,8197 / 0,8211 / 0,8204 | 0,8057 / 0,7892 / 0,7819 |
| `x_sub_scene` | 0,9116 / 0,9089 / 0,9127 | 0,8066 / 0,7999 / 0,8061 | 0,9065 / 0,9082 / 0,9066 |
| `x_sub_view` | 0,8974 / 0,8957 / 0,8989 | 0,6897 / 0,6798 / 0,6909 | 0,8874 / 0,8958 / 0,8881 |
| `x_session_scene` | 0,9244 / 0,9252 / 0,9258 | 0,8219 / 0,8240 / 0,8229 | 0,9148 / 0,9201 / 0,9159 |
| `x_session_view` | 0,9169 / 0,9176 / 0,9186 | 0,7920 / 0,7873 / 0,7918 | 0,9118 / 0,9160 / 0,9120 |

*(Ghi chú: A/M/W lần lượt là Accuracy / Macro-F1 / Weighted-F1)*

### 6.3 Kết quả đầy đủ theo modality và protocol

Trong các bảng chi tiết, số in đậm là Macro-F1 cao nhất trong cùng phương thức/protocol. Bảng tổng hợp kết quả từ các lần benchmark validation đã chạy; RGB `x_scene` gộp kết quả VideoMAE và VideoMAE2. Các `N val` khác nhau giữa các phương thức; việc so sánh chỉ thực hiện trong cùng một nhánh và protocol.

#### Skeleton — 5 kiến trúc × 6 protocol
| Protocol | Architecture | N val | Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `x_scene` | `ctrgcn` | 5.027 | 0,8474 | 0,8474 | 0,8476 |
| `x_scene` | `ctrgcn_head` | 5.027 | 0,8482 | 0,8467 | 0,8515 |
| `x_scene` | `ms_g3d` | 5.027 | 0,8122 | 0,8111 | 0,8111 |
| `x_scene` | `sta_gcn` | 5.027 | 0,8257 | 0,8257 | 0,8252 |
| `x_scene` | **`stgcn`** | 5.027 | 0,8619 | **0,8599** | 0,8615 |
| `x_view` | `ctrgcn` | 3.500 | 0,7666 | 0,7352 | 0,7576 |
| `x_view` | **`ctrgcn_head`** | 3.500 | 0,7849 | **0,7495** | 0,7735 |
| `x_view` | `ms_g3d` | 3.500 | 0,7057 | 0,6661 | 0,6982 |
| `x_view` | `sta_gcn` | 3.500 | 0,7366 | 0,6898 | 0,7269 |
| `x_view` | `stgcn` | 3.500 | 0,7643 | 0,7266 | 0,7546 |
| `x_sub_scene` | `ctrgcn` | 5.498 | 0,8907 | 0,8860 | 0,8923 |
| `x_sub_scene` | **`ctrgcn_head`** | 5.498 | 0,9116 | **0,9089** | 0,9127 |
| `x_sub_scene` | `ms_g3d` | 5.498 | 0,7932 | 0,7904 | 0,7943 |
| `x_sub_scene` | `sta_gcn` | 5.498 | 0,8694 | 0,8660 | 0,8720 |
| `x_sub_scene` | `stgcn` | 5.498 | 0,8920 | 0,8848 | 0,8949 |
| `x_sub_view` | `ctrgcn` | 5.508 | 0,8756 | 0,8775 | 0,8778 |
| `x_sub_view` | **`ctrgcn_head`** | 5.508 | 0,8974 | **0,8957** | 0,8989 |
| `x_sub_view` | `ms_g3d` | 5.508 | 0,8172 | 0,8244 | 0,8208 |
| `x_sub_view` | `sta_gcn` | 5.508 | 0,8433 | 0,8484 | 0,8462 |
| `x_sub_view` | `stgcn` | 5.508 | 0,8724 | 0,8737 | 0,8754 |
| `x_session_scene` | `ctrgcn` | 5.515 | 0,9106 | 0,9113 | 0,9128 |
| `x_session_scene` | **`ctrgcn_head`** | 5.515 | 0,9244 | **0,9252** | 0,9258 |
| `x_session_scene` | `ms_g3d` | 5.515 | 0,8582 | 0,8580 | 0,8597 |
| `x_session_scene` | `sta_gcn` | 5.515 | 0,8825 | 0,8850 | 0,8849 |
| `x_session_scene` | `stgcn` | 5.515 | 0,8994 | 0,8991 | 0,9006 |
| `x_session_view` | `ctrgcn` | 5.512 | 0,9022 | 0,9048 | 0,9050 |
| `x_session_view` | **`ctrgcn_head`** | 5.512 | 0,9169 | **0,9176** | 0,9186 |
| `x_session_view` | `ms_g3d` | 5.512 | 0,8311 | 0,8351 | 0,8329 |
| `x_session_view` | `sta_gcn` | 5.512 | 0,8367 | 0,8434 | 0,8410 |
| `x_session_view` | `stgcn` | 5.512 | 0,8824 | 0,8849 | 0,8848 |

#### IMU — 7 kiến trúc × 6 protocol
| Protocol | Architecture | N val | Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `x_scene` | `cnn_bilstm` | 1.207 | 0,6636 | 0,6581 | 0,6611 |
| `x_scene` | `cnn_bilstm_cbam` | 1.207 | 0,6802 | 0,6752 | 0,6785 |
| `x_scene` | `fckd` | 1.207 | 0,6959 | 0,6918 | 0,6958 |
| `x_scene` | `inceptiontime` | 1.207 | 0,7249 | 0,7244 | 0,7292 |
| `x_scene` | **`tcn`** | 1.207 | 0,7216 | **0,7251** | 0,7215 |
| `x_scene` | `transformer` | 1.207 | 0,6628 | 0,6561 | 0,6605 |
| `x_scene` | `xtinyhar` | 1.207 | 0,5866 | 0,5814 | 0,5837 |
| `x_view` | `cnn_bilstm` | 3.439 | 0,8020 | 0,8053 | 0,8028 |
| `x_view` | `cnn_bilstm_cbam` | 3.439 | 0,7962 | 0,7974 | 0,7968 |
| `x_view` | `fckd` | 3.439 | 0,7967 | 0,8009 | 0,7968 |
| `x_view` | `inceptiontime` | 3.439 | 0,8139 | 0,8136 | 0,8148 |
| `x_view` | **`tcn`** | 3.439 | 0,8197 | **0,8211** | 0,8204 |
| `x_view` | `transformer` | 3.439 | 0,7560 | 0,7511 | 0,7539 |
| `x_view` | `xtinyhar` | 3.439 | 0,6912 | 0,6806 | 0,6875 |
| `x_sub_scene` | `cnn_bilstm` | 1.784 | 0,7892 | 0,7813 | 0,7896 |
| `x_sub_scene` | `cnn_bilstm_cbam` | 1.784 | 0,7831 | 0,7785 | 0,7824 |
| `x_sub_scene` | `fckd` | 1.784 | 0,7461 | 0,7373 | 0,7453 |
| `x_sub_scene` | **`inceptiontime`** | 1.784 | 0,8033 | **0,8034** | 0,8042 |
| `x_sub_scene` | `tcn` | 1.784 | 0,8066 | 0,7999 | 0,8061 |
| `x_sub_scene` | `transformer` | 1.784 | 0,7539 | 0,7441 | 0,7521 |
| `x_sub_scene` | `xtinyhar` | 1.784 | 0,6827 | 0,6667 | 0,6774 |
| `x_sub_view` | `cnn_bilstm` | 4.515 | 0,6658 | 0,6631 | 0,6686 |
| `x_sub_view` | `cnn_bilstm_cbam` | 4.515 | 0,6600 | 0,6511 | 0,6604 |
| `x_sub_view` | `fckd` | 4.515 | 0,6804 | 0,6690 | 0,6807 |
| `x_sub_view` | `inceptiontime` | 4.515 | 0,6516 | 0,6430 | 0,6559 |
| `x_sub_view` | **`tcn`** | 4.515 | 0,6897 | **0,6798** | 0,6909 |
| `x_sub_view` | `transformer` | 4.515 | 0,6518 | 0,6398 | 0,6512 |
| `x_sub_view` | `xtinyhar` | 4.515 | 0,5869 | 0,5722 | 0,5856 |
| `x_session_scene` | `cnn_bilstm` | 1.769 | 0,7875 | 0,7898 | 0,7864 |
| `x_session_scene` | `cnn_bilstm_cbam` | 1.769 | 0,8157 | 0,8181 | 0,8160 |
| `x_session_scene` | `fckd` | 1.769 | 0,7784 | 0,7788 | 0,7782 |
| `x_session_scene` | `inceptiontime` | 1.769 | 0,7971 | 0,7974 | 0,8003 |
| `x_session_scene` | **`tcn`** | 1.769 | 0,8219 | **0,8240** | 0,8229 |
| `x_session_scene` | `transformer` | 1.769 | 0,7677 | 0,7631 | 0,7658 |
| `x_session_scene` | `xtinyhar` | 1.769 | 0,7015 | 0,6914 | 0,6973 |
| `x_session_view` | `cnn_bilstm` | 4.130 | 0,7772 | 0,7742 | 0,7754 |
| `x_session_view` | `cnn_bilstm_cbam` | 4.130 | 0,7603 | 0,7576 | 0,7592 |
| `x_session_view` | `fckd` | 4.130 | 0,7702 | 0,7666 | 0,7676 |
| `x_session_view` | `inceptiontime` | 4.130 | 0,7811 | 0,7799 | 0,7830 |
| `x_session_view` | **`tcn`** | 4.130 | 0,7920 | **0,7873** | 0,7918 |
| `x_session_view` | `transformer` | 4.130 | 0,7223 | 0,7149 | 0,7208 |
| `x_session_view` | `xtinyhar` | 4.130 | 0,6603 | 0,6425 | 0,6533 |

#### RGB — 6 kiến trúc × 6 protocol
| Protocol | Architecture | N val | Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `x_scene` | `mc3_18` | 5.027 | 0,7889 | 0,7882 | 0,7885 |
| `x_scene` | **`mvit_v2_s`** | 5.027 | 0,8228 | **0,8192** | 0,8258 |
| `x_scene` | `r3d_18` | 5.027 | 0,8074 | 0,8061 | 0,8058 |
| `x_scene` | `s3d` | 5.027 | 0,7259 | 0,7253 | 0,7270 |
| `x_scene` | `videomae` | 5.027 | 0,7758 | 0,7787 | 0,7782 |
| `x_scene` | `videomae2` | 5.027 | 0,7464 | 0,7419 | 0,7551 |
| `x_view` | `mc3_18` | 3.500 | 0,7817 | 0,7553 | 0,7549 |
| `x_view` | `mvit_v2_s` | 3.500 | 0,7946 | 0,7657 | 0,7692 |
| `x_view` | **`r3d_18`** | 3.500 | 0,7914 | **0,7850** | 0,7700 |
| `x_view` | `s3d` | 3.500 | 0,7657 | 0,7310 | 0,7347 |
| `x_view` | `videomae` | 3.500 | 0,7769 | 0,7376 | 0,7471 |
| `x_view` | `videomae2` | 3.500 | 0,7449 | 0,7176 | 0,7245 |
| `x_sub_scene` | `mc3_18` | 5.498 | 0,8972 | 0,9014 | 0,8975 |
| `x_sub_scene` | **`mvit_v2_s`** | 5.498 | 0,9031 | **0,9018** | 0,9029 |
| `x_sub_scene` | `r3d_18` | 5.498 | 0,8929 | 0,8954 | 0,8933 |
| `x_sub_scene` | `s3d` | 5.498 | 0,8709 | 0,8759 | 0,8708 |
| `x_sub_scene` | `videomae` | 5.498 | 0,8674 | 0,8632 | 0,8669 |
| `x_sub_scene` | `videomae2` | 5.498 | 0,8607 | 0,8595 | 0,8603 |
| `x_sub_view` | **`mc3_18`** | 5.508 | 0,8925 | **0,9006** | 0,8933 |
| `x_sub_view` | `mvit_v2_s` | 5.508 | 0,8914 | 0,8984 | 0,8922 |
| `x_sub_view` | `r3d_18` | 5.508 | 0,8805 | 0,8873 | 0,8813 |
| `x_sub_view` | `s3d` | 5.508 | 0,8513 | 0,8605 | 0,8521 |
| `x_sub_view` | `videomae` | 5.508 | 0,8588 | 0,8645 | 0,8588 |
| `x_sub_view` | `videomae2` | 5.508 | 0,8622 | 0,8672 | 0,8626 |
| `x_session_scene` | **`mc3_18`** | 5.515 | 0,9179 | **0,9224** | 0,9178 |
| `x_session_scene` | `mvit_v2_s` | 5.515 | 0,9110 | 0,9131 | 0,9119 |
| `x_session_scene` | `r3d_18` | 5.515 | 0,9008 | 0,9040 | 0,9003 |
| `x_session_scene` | `s3d` | 5.515 | 0,8872 | 0,8931 | 0,8876 |
| `x_session_scene` | `videomae` | 5.515 | 0,8752 | 0,8759 | 0,8746 |
| `x_session_scene` | `videomae2` | 5.515 | 0,8830 | 0,8869 | 0,8830 |
| `x_session_view` | `mc3_18` | 5.512 | 0,9037 | 0,9076 | 0,9038 |
| `x_session_view` | **`mvit_v2_s`** | 5.512 | 0,9060 | **0,9101** | 0,9065 |
| `x_session_view` | `r3d_18` | 5.512 | 0,9013 | 0,9056 | 0,9012 |
| `x_session_view` | `s3d` | 5.512 | 0,8813 | 0,8893 | 0,8815 |
| `x_session_view` | `videomae` | 5.512 | 0,8656 | 0,8710 | 0,8662 |
| `x_session_view` | `videomae2` | 5.512 | 0,8721 | 0,8770 | 0,8723 |

---

<details>
<summary><b>Các bảng benchmark/archive trước đây (chỉ để tham khảo)</b></summary>

Các kết quả dưới đây là benchmark validation cho từng nhánh dữ liệu, không phải kết quả fusion test.

**Legacy Skeleton cross-view benchmark** (3.727 mẫu validation)

| Kiến trúc Skeleton | Accuracy val | Macro-F1 val | Weighted-F1 val | Tham số (M) | Train (s) | Best epoch |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ctrgcn_head** | **0,9042** | **0,9031** | **0,9049** | 2,49 | 1.608,7 | 70 |
| ctrgcn | 0,8983 | 0,8986 | 0,8990 | 1,43 | 1.482,6 | 65 |
| stgcn | 0,8854 | 0,8870 | 0,8864 | 3,07 | 500,7 | 61 |
| sta_gcn | 0,8806 | 0,8814 | 0,8820 | 0,69 | 272,4 | 79 |
| ms_g3d | 0,8723 | 0,8701 | 0,8733 | 0,73 | 329,2 | 74 |

**Legacy RGB cross-view benchmark** (3.500 mẫu validation)

| Kiến trúc RGB | Accuracy val | Macro-F1 val | Weighted-F1 val | Tham số (M) | Train (s) | Best epoch |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **mc3_18** | **0,8071** | 0,7996 | **0,7884** | 11,51 | 13.398,9 | 29 |
| mvit_v2_s | 0,7991 | 0,7957 | 0,7801 | 34,26 | 45.470,9 | 20 |
| r3d_18 | 0,7826 | 0,7799 | 0,7664 | 33,18 | 11.596,5 | 30 |
| s3d | 0,7437 | 0,7382 | 0,7256 | 7,95 | 4.480,6 | 9 |
| videomae2 | 0,6840 | 0,6818 | 0,6683 | 21,90 | 10.923,6 | 20 |
| videomae | 0,6769 | 0,6668 | 0,6549 | 86,26 | 11.320,1 | 9 |

**Legacy IMU cross-view benchmark** (1.622 mẫu validation)

| Kiến trúc IMU | Accuracy val | Macro-F1 val | Weighted-F1 val | Tham số (M) | Train (s) | Best epoch |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| fckd | **0,7879** | **0,7878** | 0,7874 | 0,30 | 102,0 | 88 |
| inceptiontime | 0,7793 | 0,7805 | **0,7814** | 0,48 | 72,5 | 48 |
| transformer | 0,7793 | 0,7771 | 0,7795 | 0,40 | 102,2 | 71 |
| **tcn** | 0,7774 | 0,7765 | 0,7767 | 0,21 | 51,2 | 39 |
| cnn_bilstm_cbam | 0,7762 | 0,7725 | 0,7770 | 0,80 | 116,2 | 87 |
| cnn_bilstm | 0,7583 | 0,7539 | 0,7573 | 0,80 | 74,0 | 48 |
| xtinyhar | 0,6535 | 0,6419 | 0,6470 | 0,09 | 54,7 | 45 |

**Legacy model-selection notes**

| Nhánh | Kiến trúc dùng trong fusion | Accuracy val | Macro-F1 val | Weighted-F1 val | Tham số (M) | Lý do giữ trong cấu hình hiện tại |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Skeleton | `ctrgcn_head` | 0,9042 | 0,9031 | 0,9049 | 2,49 | Điểm cao nhất trong các kiến trúc được giữ lại |
| RGB | `mc3_18` | 0,8071 | 0,7996 | 0,7884 | 11,51 | Accuracy/Macro-F1/Weighted-F1 cao nhất |
| IMU | `tcn` | 0,7774 | 0,7765 | 0,7767 | 0,21 | Mô hình gọn, thời gian huấn luyện thấp |

**Archived architecture-screening summary** (Trung bình không trọng số qua 6 protocol)

| Nhánh | Kiến trúc | Tham số (M) | Accuracy TB | Macro-F1 TB | Weighted-F1 TB |
| :--- | :--- | ---: | ---: | ---: | ---: |
| IMU | `tcn` | 0,21 | 0,7753 | **0,7729** | 0,7756 |
| IMU | `inceptiontime` | 0,48 | 0,7620 | 0,7603 | 0,7646 |
| IMU | `cnn_bilstm_cbam` | 0,80 | 0,7492 | 0,7463 | 0,7489 |
| IMU | `cnn_bilstm` | 0,80 | 0,7476 | 0,7453 | 0,7473 |
| IMU | `fckd` | 0,30 | 0,7446 | 0,7407 | 0,7441 |
| IMU | `transformer` | 0,40 | 0,7191 | 0,7115 | 0,7174 |
| IMU | `xtinyhar` | 0,09 | 0,6515 | 0,6391 | 0,6475 |
| Skeleton | `ctrgcn_head` | 2,49 | **0,8806** | **0,8739** | 0,8802 |
| Skeleton | `ctrgcn` | 1,43 | 0,8655 | 0,8604 | 0,8655 |
| Skeleton | `stgcn` | 3,07 | 0,8621 | 0,8549 | 0,8620 |
| Skeleton | `sta_gcn` | 0,69 | 0,8324 | 0,8264 | 0,8327 |
| Skeleton | `ms_g3d` | 0,73 | 0,8029 | 0,7975 | 0,8028 |
| RGB | `mvit_v2_s` | 34,26 | **0,8715** | **0,8681** | 0,8681 |
| RGB | `r3d_18` | 33,18 | 0,8624 | 0,8639 | 0,8587 |
| RGB | `mc3_18` | 11,51 | 0,8637 | 0,8626 | 0,8593 |
| RGB | `videomae` | 86,25 | 0,8366 | 0,8318 | 0,8320 |
| RGB | `s3d` | 7,95 | 0,8304 | 0,8292 | 0,8256 |
| RGB | `videomae2` | 21,89 | 0,8282 | 0,8250 | 0,8263 |

</details>

---

## 7. Phương pháp fusion và giao thức OOF (lưu trữ lịch sử)

Các mục 7–8 bên dưới mô tả benchmark decision-level voting lịch sử. Mã voting và run outputs đã được gỡ theo đợt dọn dẹp ngày 2026-12-16; các số liệu trong tài liệu chỉ là bản ghi tham khảo, không phải kết quả có thể tái lập từ source hiện tại. Pipeline đang dùng là feature-level FTMT được mô tả tại mục 3.2.1 và các script benchmark 19/23.

Sau khi benchmark và cố định các model đơn phương thức, xác suất đầu ra được căn chỉnh theo cùng `clip_id`. Các thí nghiệm bao gồm ba tổ hợp đôi và một tổ hợp ba phương thức; đồng thời chạy từng phương thức đơn làm baseline.

### 7.1 Voting
- **Hard voting:** Mỗi model bỏ một phiếu cho lớp có xác suất lớn nhất. Nhãn có số phiếu nhiều nhất là dự đoán tổng hợp.
- **Average probability:** Lấy trung bình đều các vector xác suất của các phương thức rồi chọn lớp có xác suất tổng hợp cao nhất.
- **Weighted probability:** Tính tổng xác suất có trọng số \(P(c)=\sum_m w_m P_m(c)\) với tổng trọng số bằng 1. Lưới trọng số được tìm trên dự đoán OOF train để tối ưu macro-F1; trọng số sau đó được giữ cố định khi áp dụng lên validation. Nhãn validation chỉ dùng để tính metric.

### 7.2 Attention-based fusion
Attention nhận vector xác suất từ các phương thức làm đầu vào và học cách phối hợp chúng. Bốn biến thể được khảo sát:
- `self`: Self-attention trên các phương thức.
- `cross`: Cross-attention giữa các phương thức.
- `adaptive`: Attention với điều chỉnh phụ thuộc đầu vào.
- `gate_cross`: Cơ chế gating kết hợp cross-attention.

Meta-fuser được huấn luyện trên dự đoán OOF train. Một phần dữ liệu train OOF được dành cho early stopping bằng stratified split 15% (seed 42). Bốn biến thể sử dụng AdamW, learning rate 0,001, weight decay 0,001, batch size 512, cross-entropy, tối đa 80 epoch, patience 10, 2 attention heads, hidden dimension 32 và dropout 0,3.

### 7.3 Vì sao dùng OOF
Nếu học trọng số hoặc attention trên dự đoán in-sample, base model đã thấy những clip đó khi huấn luyện; xác suất thường quá lạc quan. OOF (out-of-fold) hạn chế vấn đề này thông qua quy trình:
1. Chia manifest train thành 5 fold bằng `StratifiedGroupKFold`, shuffle, seed 42; stratify theo `class_id`.
2. Group key là `(subject, scene, session, action)`. Với mỗi fold, huấn luyện base model trên bốn fold còn lại.
3. Dự đoán fold bị giữ lại; mỗi clip được dự đoán bởi model chưa train trên chính clip đó.
4. Ghép các dự đoán OOF theo `clip_id` và dùng chúng để fit trọng số voting hoặc attention.
5. Đánh giá trên validation; quy trình sáu protocol hiện không tạo internal test split.

Kiểm tra lại đúng splitter trên sáu manifest train cho thấy composite group không bị chia qua các fold, nhưng cả 20 subject đều xuất hiện ở nhiều fold trong từng protocol. Do đó OOF không subject-independent.

### 7.4 Matched intersections và artifact theo protocol

Các phương pháp E1--E7 trong một protocol được đánh giá trên cùng giao validation đã căn chỉnh cho ba phương thức. `OOF fit` là số clip train có đủ dự đoán OOF để fit fusion.

| Protocol | OOF fit clips | Validation clips | Kết quả chi tiết |
| :--- | ---: | ---: | :--- |
| `x_scene` | 3.143 | 1.207 | Lưu trữ lịch sử; run output đã xóa |
| `x_view` | 5.240 | 3.439 | Lưu trữ lịch sử; run output đã xóa |
| `x_sub_scene` | 6.895 | 1.784 | Lưu trữ lịch sử; run output đã xóa |
| `x_sub_view` | 4.164 | 4.515 | Lưu trữ lịch sử; run output đã xóa |
| `x_session_scene` | 6.910 | 1.769 | Lưu trữ lịch sử; run output đã xóa |
| `x_session_view` | 4.549 | 4.130 | Lưu trữ lịch sử; run output đã xóa |

## 8. Kết quả fusion đầy đủ trên validation

Các bảng dưới đây là số liệu decision-voting cũ, chỉ lưu tham khảo. Source fusion cũ và outputs tương ứng đã bị xóa; không dùng các số liệu này để mô tả pipeline đang có.
Tất cả kết quả trong mục này sử dụng matched validation intersection theo từng protocol. Trong các ô là Accuracy / Macro-F1 / Weighted-F1 (A/M/W).

### Baseline đơn modality trên matched intersection
| Protocol | N val | E1 Skeleton (A/M/W) | E2 IMU (A/M/W) | E3 RGB (A/M/W) |
| :--- | ---: | :--- | :--- | :--- |
| `x_scene` | 1.207 | 0,8865 / 0,8840 / 0,8885 | 0,7216 / 0,7251 / 0,7215 | 0,8128 / 0,8036 / 0,8042 |
| `x_view` | 3.439 | 0,7831 / 0,7487 / 0,7719 | 0,8197 / 0,8211 / 0,8204 | 0,8049 / 0,7886 / 0,7810 |
| `x_sub_scene` | 1.784 | 0,9221 / 0,9199 / 0,9231 | 0,8066 / 0,7999 / 0,8061 | 0,8946 / 0,8968 / 0,8921 |
| `x_sub_view` | 4.515 | 0,8999 / 0,8978 / 0,9017 | 0,6897 / 0,6798 / 0,6909 | 0,8897 / 0,8977 / 0,8905 |
| `x_session_scene` | 1.769 | 0,9243 / 0,9240 / 0,9253 | 0,8219 / 0,8240 / 0,8229 | 0,9028 / 0,9125 / 0,9048 |
| `x_session_view` | 4.130 | 0,9177 / 0,9212 / 0,9194 | 0,7920 / 0,7873 / 0,7918 | 0,9094 / 0,9149 / 0,9096 |

### E4 — Skeleton + IMU
| Protocol | N val | Hard (A/M/W) | Average (A/M/W) | OOF-weighted (A/M/W) | Self-attn. (A/M/W) | Cross-attn. (A/M/W) | Adaptive (A/M/W) | Gate-cross (A/M/W) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `x_scene` | 1.207 | 0,9097 / 0,9049 / 0,9111 | 0,9105 / 0,9056 / 0,9119 | 0,9105 / 0,9056 / 0,9119 | 0,9180 / 0,9067 / 0,9159 | 0,9014 / 0,8858 / 0,8966 | 0,8964 / 0,8819 / 0,8918 | 0,9246 / 0,9099 / 0,9197 |
| `x_view` | 3.439 | 0,9055 / 0,8952 / 0,9037 | 0,9090 / 0,8993 / 0,9072 | 0,9090 / 0,8993 / 0,9072 | 0,8514 / 0,8128 / 0,8394 | 0,8566 / 0,8123 / 0,8438 | 0,8479 / 0,8048 / 0,8348 | 0,8549 / 0,8160 / 0,8433 |
| `x_sub_scene` | 1.784 | 0,9574 / 0,9512 / 0,9578 | 0,9580 / 0,9523 / 0,9584 | 0,9580 / 0,9523 / 0,9584 | 0,9507 / 0,9440 / 0,9501 | 0,9479 / 0,9406 / 0,9471 | 0,9484 / 0,9407 / 0,9484 | 0,9439 / 0,9390 / 0,9437 |
| `x_sub_view` | 4.515 | 0,9260 / 0,9174 / 0,9256 | 0,9271 / 0,9183 / 0,9267 | 0,9271 / 0,9183 / 0,9267 | 0,9189 / 0,9063 / 0,9173 | 0,9214 / 0,9086 / 0,9198 | 0,9143 / 0,9021 / 0,9126 | 0,9198 / 0,9074 / 0,9182 |
| `x_session_scene` | 1.769 | 0,9604 / 0,9569 / 0,9606 | 0,9604 / 0,9569 / 0,9606 | 0,9604 / 0,9569 / 0,9606 | 0,9599 / 0,9548 / 0,9594 | 0,9570 / 0,9519 / 0,9562 | 0,9503 / 0,9449 / 0,9498 | 0,9553 / 0,9515 / 0,9545 |
| `x_session_view` | 4.130 | 0,9516 / 0,9501 / 0,9519 | 0,9535 / 0,9518 / 0,9539 | 0,9535 / 0,9518 / 0,9539 | 0,9482 / 0,9451 / 0,9485 | 0,9443 / 0,9376 / 0,9423 | 0,9441 / 0,9408 / 0,9442 | 0,9513 / 0,9472 / 0,9507 |

### E5 — Skeleton + RGB
| Protocol | N val | Hard (A/M/W) | Average (A/M/W) | OOF-weighted (A/M/W) | Self-attn. (A/M/W) | Cross-attn. (A/M/W) | Adaptive (A/M/W) | Gate-cross (A/M/W) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `x_scene` | 1.207 | 0,9105 / 0,9000 / 0,9089 | 0,9089 / 0,8968 / 0,9068 | 0,9089 / 0,8968 / 0,9068 | 0,9056 / 0,8903 / 0,8984 | 0,9022 / 0,8896 / 0,8973 | 0,9072 / 0,8908 / 0,9002 | 0,9163 / 0,8998 / 0,9093 |
| `x_view` | 3.439 | 0,8604 / 0,8222 / 0,8485 | 0,8616 / 0,8232 / 0,8497 | 0,8616 / 0,8232 / 0,8497 | 0,8436 / 0,8102 / 0,8276 | 0,8375 / 0,7986 / 0,8175 | 0,8485 / 0,8175 / 0,8344 | 0,8465 / 0,8136 / 0,8321 |
| `x_sub_scene` | 1.784 | 0,9484 / 0,9446 / 0,9489 | 0,9490 / 0,9450 / 0,9494 | 0,9490 / 0,9450 / 0,9494 | 0,9568 / 0,9508 / 0,9555 | 0,9552 / 0,9488 / 0,9536 | 0,9546 / 0,9494 / 0,9529 | 0,9557 / 0,9488 / 0,9541 |
| `x_sub_view` | 4.515 | 0,9409 / 0,9390 / 0,9414 | 0,9413 / 0,9395 / 0,9419 | 0,9413 / 0,9395 / 0,9419 | 0,9384 / 0,9287 / 0,9368 | 0,9411 / 0,9342 / 0,9399 | 0,9431 / 0,9357 / 0,9417 | 0,9404 / 0,9324 / 0,9387 |
| `x_session_scene` | 1.769 | 0,9616 / 0,9618 / 0,9620 | 0,9621 / 0,9623 / 0,9626 | 0,9621 / 0,9623 / 0,9626 | 0,9672 / 0,9652 / 0,9675 | 0,9627 / 0,9610 / 0,9628 | 0,9633 / 0,9590 / 0,9633 | 0,9661 / 0,9634 / 0,9659 |
| `x_session_view` | 4.130 | 0,9603 / 0,9600 / 0,9605 | 0,9605 / 0,9602 / 0,9607 | 0,9605 / 0,9602 / 0,9607 | 0,9622 / 0,9582 / 0,9605 | 0,9542 / 0,9399 / 0,9470 | 0,9637 / 0,9612 / 0,9628 | 0,9625 / 0,9592 / 0,9609 |

### E6 — IMU + RGB
| Protocol | N val | Hard (A/M/W) | Average (A/M/W) | OOF-weighted (A/M/W) | Self-attn. (A/M/W) | Cross-attn. (A/M/W) | Adaptive (A/M/W) | Gate-cross (A/M/W) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `x_scene` | 1.207 | 0,8732 / 0,8634 / 0,8676 | 0,8716 / 0,8617 / 0,8663 | 0,8716 / 0,8617 / 0,8663 | 0,8509 / 0,8413 / 0,8412 | 0,8401 / 0,8271 / 0,8293 | 0,8442 / 0,8309 / 0,8332 | 0,8650 / 0,8526 / 0,8557 |
| `x_view` | 3.439 | 0,9317 / 0,9283 / 0,9313 | 0,9328 / 0,9298 / 0,9326 | 0,9328 / 0,9298 / 0,9326 | 0,8540 / 0,8317 / 0,8318 | 0,8523 / 0,8305 / 0,8399 | 0,8465 / 0,8213 / 0,8262 | 0,8584 / 0,8380 / 0,8380 |
| `x_sub_scene` | 1.784 | 0,9529 / 0,9451 / 0,9518 | 0,9535 / 0,9460 / 0,9523 | 0,9535 / 0,9460 / 0,9523 | 0,9557 / 0,9501 / 0,9544 | 0,9417 / 0,9364 / 0,9398 | 0,9512 / 0,9466 / 0,9499 | 0,9518 / 0,9459 / 0,9499 |
| `x_sub_view` | 4.515 | 0,9216 / 0,9199 / 0,9209 | 0,9209 / 0,9192 / 0,9203 | 0,9209 / 0,9192 / 0,9203 | 0,9178 / 0,9166 / 0,9171 | 0,9112 / 0,9071 / 0,9084 | 0,9147 / 0,9138 / 0,9133 | 0,9118 / 0,9088 / 0,9098 |
| `x_session_scene` | 1.769 | 0,9486 / 0,9469 / 0,9488 | 0,9508 / 0,9495 / 0,9512 | 0,9508 / 0,9495 / 0,9512 | 0,9666 / 0,9660 / 0,9671 | 0,9587 / 0,9559 / 0,9585 | 0,9655 / 0,9652 / 0,9660 | 0,9638 / 0,9629 / 0,9644 |
| `x_session_view` | 4.130 | 0,9453 / 0,9452 / 0,9450 | 0,9460 / 0,9458 / 0,9457 | 0,9499 / 0,9503 / 0,9497 | 0,9419 / 0,9401 / 0,9411 | 0,9387 / 0,9344 / 0,9360 | 0,9465 / 0,9475 / 0,9462 | 0,9489 / 0,9497 / 0,9480 |

### E7 — Skeleton + IMU + RGB
| Protocol | N val | Hard (A/M/W) | Average (A/M/W) | OOF-weighted (A/M/W) | Self-attn. (A/M/W) | Cross-attn. (A/M/W) | Adaptive (A/M/W) | Gate-cross (A/M/W) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `x_scene` | 1.207 | 0,9271 / 0,9196 / 0,9265 | 0,9254 / 0,9129 / 0,9230 | 0,9287 / 0,9154 / 0,9252 | 0,9304 / 0,9121 / 0,9236 | 0,9138 / 0,8961 / 0,9061 | 0,9114 / 0,8939 / 0,9048 | 0,9354 / 0,9173 / 0,9287 |
| `x_view` | 3.439 | 0,9401 / 0,9320 / 0,9381 | 0,9424 / 0,9333 / 0,9402 | 0,9421 / 0,9315 / 0,9395 | 0,8965 / 0,8732 / 0,8886 | 0,8965 / 0,8669 / 0,8881 | 0,9067 / 0,8774 / 0,8976 | 0,9110 / 0,8875 / 0,9043 |
| `x_sub_scene` | 1.784 | 0,9697 / 0,9662 / 0,9697 | 0,9714 / 0,9663 / 0,9715 | 0,9720 / 0,9663 / 0,9718 | 0,9697 / 0,9641 / 0,9691 | 0,9652 / 0,9577 / 0,9641 | 0,9675 / 0,9607 / 0,9666 | 0,9669 / 0,9589 / 0,9659 |
| `x_sub_view` | 4.515 | 0,9548 / 0,9516 / 0,9549 | 0,9579 / 0,9534 / 0,9578 | 0,9564 / 0,9517 / 0,9561 | 0,9477 / 0,9379 / 0,9464 | 0,9471 / 0,9364 / 0,9446 | 0,9455 / 0,9365 / 0,9442 | 0,9508 / 0,9419 / 0,9496 |
| `x_session_scene` | 1.769 | 0,9712 / 0,9695 / 0,9717 | 0,9780 / 0,9767 / 0,9783 | 0,9791 / 0,9773 / 0,9794 | 0,9791 / 0,9748 / 0,9788 | 0,9785 / 0,9744 / 0,9783 | 0,9746 / 0,9692 / 0,9744 | 0,9785 / 0,9742 / 0,9785 |
| `x_session_view` | 4.130 | 0,9707 / 0,9701 / 0,9709 | 0,9770 / 0,9761 / 0,9771 | 0,9743 / 0,9730 / 0,9744 | 0,9678 / 0,9621 / 0,9655 | 0,9712 / 0,9678 / 0,9705 | 0,9702 / 0,9676 / 0,9695 | 0,9758 / 0,9744 / 0,9756 |

Theo Macro-F1 trung bình E7, `Average` đạt kết quả cao nhất (0,9531); OOF-weighted có Accuracy trung bình cao hơn 0,0001 (0,9588 so với 0,9587) nhưng Macro-F1 thấp hơn 0,0006. Vì ưu tiên Macro-F1, `Average` là cấu hình E7 được chọn để báo cáo. Không có phương pháp nào thắng tuyệt đối trên mọi tổ hợp/protocol.

<details>
<summary><b>Kết quả fusion lịch sử trên cross-view test (không trộn với validation hiện tại)</b></summary>

Các số liệu trong mục này được tạo bởi quy trình split cũ và chỉ lưu làm tham chiếu lịch sử (OOF fit: 4.861 mẫu; Test: 1.619 mẫu).

| Thí nghiệm | Method | Accuracy | Macro-F1 | Weighted-F1 | Trọng số voting |
| :--- | :--- | ---: | ---: | ---: | :--- |
| E1: Skeleton | Single | 0,9271 | 0,9247 | 0,9283 | — |
| E2: IMU | Single | 0,7801 | 0,7737 | 0,7803 | — |
| E3: RGB | Single | 0,8660 | 0,8789 | 0,8679 | — |
| E4: Skeleton + IMU | Hard | 0,9531 | 0,9503 | 0,9539 | 0,5 / 0,5 |
| E4: Skeleton + IMU | Average | 0,9543 | 0,9513 | 0,9551 | 0,5 / 0,5 |
| E4: Skeleton + IMU | Attention-self | 0,9450 | 0,9366 | 0,9429 | — |
| E5: Skeleton + RGB | Hard | 0,9500 | 0,9476 | 0,9504 | 0,5 / 0,5 |
| E5: Skeleton + RGB | Attention-self | 0,9599 | 0,9570 | 0,9594 | — |
| E6: IMU + RGB | Hard | 0,9438 | 0,9429 | 0,9437 | 0,5 / 0,5 |
| E6: IMU + RGB | Average | 0,9456 | 0,9445 | 0,9455 | 0,5 / 0,5 |
| E7: Skeleton + IMU + RGB | Hard | 0,9642 | **0,9626** | 0,9646 | 1/3 mỗi modality |
| E7: Skeleton + IMU + RGB | Average | 0,9648 | 0,9617 | **0,9651** | 1/3 mỗi modality |
| E7: Skeleton + IMU + RGB | Attention-self | **0,9660** | 0,9587 | 0,9636 | — |

*Lưu ý: Bảng trên đã rút gọn một số phương pháp attention để dễ nhìn. Các giá trị in đậm chỉ đánh dấu metric lớn nhất trong nhóm E7. Kết quả test này đã được quan sát, không nên dùng để chọn hyperparameter rồi xem lại chính test như một đánh giá độc lập.*
</details>

## 9. Tái lập thí nghiệm

### 9.1 Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'không có')"
```

Lệnh trên cài PyTorch kèm runtime CUDA 12.8. Nếu dùng GPU NVIDIA khác, chọn wheel phù hợp tại trang cài đặt chính thức của PyTorch. Các thư viện EDA, xử lý ảnh và collector được khai báo trong `requirements.txt`. `decord` chỉ cài trên Python dưới 3.13; Python 3.13 dùng OpenCV để đọc video.

### 9.2 Tạo sáu protocol

```bash
python tools/prepare_mmact.py --split cross_view
python tools/prepare_mmact.py --split cross_scene
python tools/prepare_rgb_mmact.py
python scripts/01_generate_protocol_manifests.py --seed 42 --upload-complete
```

Output nằm ở `data/processed/MMAct/manifests/protocols/<protocol>/`: `rgb/train.csv`, `skeleton/train.csv`, `imu/train.csv` và các file `val.csv` tương ứng. Dataset còn đang upload có thể chạy generator không kèm `--upload-complete` để tạo snapshot tạm; audit sẽ đánh dấu `INCOMPLETE`.

### 9.3 Chạy EDA

```bash
python scripts/03_run_eda.py \
  --protocol x_sub_scene \
  --subset all \
  --manifest-dir data/processed/MMAct/manifests/protocols \
  --output-root outputs/eda
```

### 9.4 Huấn luyện modality

```bash
python scripts/08_benchmark_models.py \
  --modality skeleton --mode train --protocol x_view \
  --architectures ctrgcn_head \
  --manifest-dir data/processed/MMAct/manifests/protocols/x_view/skeleton

python scripts/08_benchmark_models.py \
  --modality imu --mode train --protocol x_view \
  --architectures tcn \
  --manifest-dir data/processed/MMAct/manifests/protocols/x_view/imu

python scripts/08_benchmark_models.py \
  --modality rgb --mode train --protocol x_view \
  --architectures mc3_18 \
  --epochs 25 \
  --manifest-dir data/processed/MMAct/manifests/protocols/x_view/rgb
```

### 9.5 Huấn luyện và benchmark untrimmed feature fusion

```bash
# Chỉ chạy 2 lệnh đầu nếu recording chưa được chuẩn bị.
python scripts/13_prepare_untrimmed_continuous.py --split train
python scripts/13_prepare_untrimmed_continuous.py --split val
python scripts/14_prepare_untrimmed_windows.py \
  --output-root data/processed/MMAct/untrimmed_windows/x_session_untrimmed_boundary_v2 \
  --window-sec 5 --step-sec 0.5 --tokens 8

python scripts/15_train_untrimmed_modalities.py \
  --manifest-dir data/processed/MMAct/untrimmed_windows/x_session_untrimmed_boundary_v2 \
  --modalities skeleton imu --seeds 42 43 44 \
  --batch-size 256 --num-workers 8 --device cuda:0

python scripts/15_train_untrimmed_modalities.py \
  --manifest-dir data/processed/MMAct/untrimmed_windows/x_session_untrimmed_boundary_v2 \
  --modalities rgb --seeds 42 43 44 \
  --batch-size 4 --num-workers 8 --epochs 20 --device cuda:0 --share-rgb-loader

python scripts/16_run_untrimmed_fusion_benchmark.py \
  --manifest-dir data/processed/MMAct/untrimmed_windows/x_session_untrimmed_boundary_v2 \
  --seeds 42 43 44 --batch-size 32 --device cuda:0
```

Chạy liên tiếp theo thứ tự trên; skeleton/IMU hoàn tất trước RGB. RGB giữ chung DataLoader qua ba seed. Với untrimmed RGB, wrapper bật NVDEC, locality sampler và `spawn`: mỗi epoch tạo kế hoạch frame có seed; các window cùng video trong một batch gom frame index, loại index trùng, rồi giải mã/resize/normalize theo lô trên GPU. Các window của cùng video được gom thành một tensor trước khi chuyển một lần về CPU cho DataLoader, rồi gửi lên GPU khi train. Trainer giữ loss và prediction/label trên GPU trong epoch, chỉ đồng bộ khi tổng hợp metric cuối epoch. Train và validation được chạy luân phiên và giải phóng worker tương ứng giữa hai pha; có thể đặt batch/worker riêng bằng `batch_size`, `val_batch_size`, `train_num_workers` và `val_num_workers`. Nếu không có NVIDIA GPU/driver video, không bật `--nvdec` ở lệnh standalone. RGB mặc định tối đa 20 epoch và không chạy lượt full-evaluation train dư thừa sau train. Bước fusion cần checkpoint ba modality do các bước train tạo. Manifest dùng recording đầy đủ, không crop theo annotation. Continuous inference dùng checkpoint feature-fusion đã train:

```bash
python scripts/17_run_continuous.py \
  --fusion-checkpoint outputs/runs/untrimmed_x_session_fusion/hierarchical_fusion/<run>/best.pt \
  --source-split val --device cuda:0
python scripts/18_eval_continuous.py \
  --run-dir outputs/runs/continuous/<run> \
  --source-split val
```
