# CTMF-Net: Nhận dạng hoạt động liên tục đa phương thức qua fusion đặc trưng thời gian–phương thức

## Mục lục

- [Bắt đầu nhanh](#bat-dau-nhanh)
- [Giới thiệu](#1-gioi-thieu)
- [Mục tiêu nghiên cứu và phạm vi](#2-muc-tieu-nghien-cuu-va-pham-vi)
- [Dữ liệu và phân tích khám phá](#3-du-lieu-va-phan-tich-kham-pha)
- [Tiền xử lý dữ liệu](#4-tien-xu-li-du-lieu)
- [Kiến trúc đề xuất CTMF-Net](#5-kien-truc-de-xuat-ctmf-net)
- [Công thức tính toán từng bước](#6-cong-thuc-tinh-toan-tung-buoc)
- [Ví dụ video demo](#7-vi-du-video-demo)
- [Kết quả thực nghiệm](#8-ket-qua-thuc-nghiem)
- [Tái lập thí nghiệm](#9-tai-lap-thi-nghiem)
- [Giấy phép](#giay-phep)

---

## Bắt đầu nhanh

Repository này là pipeline nghiên cứu, không phải package cài bằng `pip`. Dữ liệu gốc không được lưu trong Git; cần chuẩn bị dataset riêng theo cấu trúc ở [`data/raw/README.md`](data/raw/README.md) và hướng dẫn ở [mục 3](#3-du-lieu-va-phan-tich-kham-pha). Thư mục `data/raw`, `data/processed`, `data/CWV-HAR` và `data/UTD-MHAD` được Git ignore.

1. Tạo môi trường theo [mục 9.1](#91-cai-dat-moi-truong).
2. Đặt dữ liệu vào đúng thư mục, rồi tạo manifest MMAct theo [mục 9.2](#92-taommact-manifest).
3. Chạy EDA theo [mục 9.3](#93-chay-mmact-eda).
4. Chạy pipeline UTD-MHAD end-to-end theo [mục 9.5–9.7](#95-chuan-bi-utd-mhad).

Các lệnh và cấu hình chính nằm trong `scripts/`, `configs/`; mô tả mô hình và kết quả ở [mục 5–8](#5-kien-truc-de-xuat-ctmf-net). Manuscript nghiên cứu có tại [`docs/MMAct_Continuous_Multimodal_HAR_Paper.md`](docs/MMAct_Continuous_Multimodal_HAR_Paper.md).

### Cấu trúc repository

```text
configs/       cấu hình dataset, encoder và training
scripts/       preprocessing, training, benchmark và inference
src/           data loaders, models, fusion và evaluation
data/          dataset cục bộ và manifest đã tạo (không commit)
outputs/       EDA, run artifact, log và kết quả chạy
collect_data/  tiện ích thu thập CWV-HAR
docs/          manuscript và hình kiến trúc
```

---

## 1. Giới thiệu

Nhận dạng hoạt động người (Human Activity Recognition, HAR) thường được đánh giá trên clip đã cắt sẵn: mô hình nhận một đoạn ngắn và trả về nhãn hành động. Trong ứng dụng liên tục, hệ thống phải xử lý video dài chưa biết trước ranh giới hành động, xác định **hành động nào đang diễn ra, bắt đầu ở đâu và kết thúc khi nào**. Vì vậy, phân loại clip tốt chưa đủ để giải quyết bài toán nhận dạng và định vị hành động trên timeline.

RGB, skeleton và IMU mô tả chuyển động từ những góc nhìn khác nhau. RGB giữ thông tin ngoại quan và bối cảnh; skeleton biểu diễn tư thế và cấu trúc chuyển động; IMU ghi lại gia tốc và vận tốc góc. Kết hợp chúng có thể bổ sung tín hiệu khi một nguồn chưa đủ rõ, nhưng cũng đặt ra ba khó khăn: biểu diễn và tần số lấy mẫu khác nhau, độ tin cậy thay đổi theo tình huống, và một modality có thể bị suy giảm hoặc không có. Gộp mỗi clip thành một vector duy nhất trước khi tương tác sẽ làm mất cấu trúc thời gian cần cho việc định vị hành động.

Repository này nghiên cứu **CTMF-Net**, một pipeline fusion ở mức đặc trưng cho RGB, skeleton và IMU. Mỗi encoder tạo chuỗi đặc trưng riêng; các chuỗi được gom về cùng `K=8` token thời gian và chiếu về cùng kích thước. FTMT (Factorized Temporal–Modality Transformer) xử lý tương tác theo thời gian và tương tác giữa modality thành hai bước riêng. Từ biểu diễn đã fusion, các head dự đoán nhãn hành động và xác suất boundary start/end ở từng token; bộ giải mã liên kết dự đoán thành các segment trên timeline.

Cách căn chỉnh trong pipeline là **đưa các chuỗi đặc trưng về cùng số bin thời gian**. Nó đồng nhất chiều dài biểu diễn để fusion, nhưng không hiệu chỉnh clock drift giữa thiết bị cảm biến. Tương tự, đánh giá missing-modality kiểm tra độ bền khi đặc trưng đầu vào bị zero hoặc nhiễu; đây chưa phải mô phỏng đầy đủ lỗi cảm biến ngoài thực địa. Các giới hạn này được giữ rõ khi diễn giải kết quả.

## 2. Mục tiêu nghiên cứu và phạm vi

Mục tiêu là xây dựng và đánh giá một pipeline có thể giữ thông tin thời gian khi fusion ba modality, rồi kiểm tra cả chất lượng nhận dạng lẫn khả năng định vị hành động. Nghiên cứu được tổ chức thành bốn câu hỏi:

1. **Lựa chọn encoder:** encoder nào phù hợp cho RGB, skeleton và IMU trên các protocol MMAct clipped khác nhau?
2. **Thiết kế fusion:** temporal operator, modality operator và quy tắc aggregation nào hoạt động tốt khi huấn luyện fusion trên dữ liệu untrimmed?
3. **Đóng góp và độ bền:** từng modality đóng góp ra sao, và modality dropout có giảm suy giảm khi đầu vào bị nhiễu hoặc bị thiếu không?
4. **Khả năng áp dụng lại:** cùng kiến trúc có thể được huấn luyện lại trên CWV-HAR và UTD-MHAD với kết quả như thế nào?

Các đóng góp và phạm vi của repository:

- Quy trình chọn encoder từ benchmark unimodal trên sáu protocol MMAct clipped, sau đó dùng các encoder đại diện trong thí nghiệm fusion untrimmed.
- Kiến trúc feature-level fusion với `K=8` token, FTMT phân rã temporal/modality interaction, action head và boundary head; các lựa chọn operator và fusion được so sánh bằng ablation.
- CWV-HAR, bộ dữ liệu continuous tự thu với 20 subject, được dùng để đánh giá lại pipeline trên các session validation. UTD-MHAD được dùng để đánh giá clip-level sau khi huấn luyện lại.
- Phân tích modality contribution và robustness trên MMAct, bao gồm thí nghiệm modality dropout.

Kết quả hiện tại chủ yếu là validation: fusion MMAct chưa vượt skeleton-only về Macro-F1, và đánh giá Cam4 chưa bảo đảm subject/session-disjoint. Vì vậy, repository báo cáo cả kết quả tích cực lẫn giới hạn; không diễn giải các thí nghiệm này thành hiệu năng independent-test hoặc zero-shot transfer.

### 2.1 Các đơn vị đánh giá

Dự án dùng ba đơn vị metric khác nhau:

| Đơn vị | Phạm vi | Metric chính |
|---|---|---|
| Clip | Một clip đã trim | Accuracy, Macro-F1, Weighted-F1 |
| Window/token | Một cửa sổ 5 giây hoặc 8 token trong cửa sổ | Action Accuracy, Macro-F1, Weighted-F1 |
| Recording | Cả timeline continuous | Frame accuracy, frame Macro-F1, segment P/R/F1, temporal IoU, boundary F1 |

Không so sánh trực tiếp Accuracy clip với frame accuracy. Không so sánh segment F1 với Accuracy window.

## 3. Dữ liệu và phân tích khám phá

Repository hiện sử dụng ba dataset:

| Dataset | Vai trò | Dạng dữ liệu | Protocol chính |
|---|---|---|---|
| MMAct | Chọn encoder, benchmark fusion, robustness | Trimmed và untrimmed | Sáu protocol clipped; `x_session_untrimmed` |
| CWV-HAR | Dataset tự thu, đánh giá continuous | Native continuous | `x_session` |
| UTD-MHAD | Evaluation/architecture portability | Trimmed clips | `x_subject` |

### 3.1 MMAct

MMAct gồm 20 subject, dữ liệu RGB, skeleton và IMU. Dự án dùng 35 lớp activity cho clipped benchmark. Khi chuyển sang continuous, background được thêm thành lớp thứ 36.

#### 3.1.1 MMAct clipped

Sáu protocol được so sánh:

| Protocol | Cách chia |
|---|---|
| `x_scene` | cross-scene split |
| `x_view` | cross-view split |
| `x_sub_scene` | stratified split theo `(subject, scene)` |
| `x_sub_view` | stratified split theo `(subject, camera)` |
| `x_session_scene` | stratified split theo `(subject, scene, session)` |
| `x_session_view` | stratified split theo `(subject, camera, session)` |

Tên protocol không tự bảo đảm subject-disjoint. Audit trong snapshot hiện có cho thấy các subject xuất hiện ở cả train và validation ở một số protocol dẫn xuất.

Các protocol `x_scene` và `x_view` giữ nguyên train/validation assignment từ source cross-scene và cross-view. Bốn protocol còn lại được tạo bằng `StratifiedGroupKFold` với 5 folds, shuffle và seed 42; fold đầu tiên tạo split xấp xỉ 80/20. Group lần lượt là `(subject, scene)`, `(subject, camera)`, `(subject, scene, session)` và `(subject, camera, session)`. Cách chia này giữ các group nguyên vẹn giữa train và validation, đồng thời stratify theo class ở mức khả thi.

**Table 2. MMAct Clipped-Data Protocols and Split Sizes**

| Protocol | RGB / Skeleton Train | RGB / Skeleton Val | IMU Train | IMU Val |
|---|---:|---:|---:|---:|
| `x_scene` | 12,793 | 5,027 | 3,143 | 1,207 |
| `x_view` | 17,674 | 3,500 | 5,240 | 3,439 |
| `x_sub_scene` | 22,029 | 5,498 | 6,895 | 1,784 |
| `x_sub_view` | 22,019 | 5,508 | 4,164 | 4,515 |
| `x_session_scene` | 22,012 | 5,515 | 6,910 | 1,769 |
| `x_session_view` | 22,015 | 5,512 | 4,549 | 4,130 |

`x_scene` và `x_view` là hai split nguồn cross-scene/cross-view. Các tên `x_sub_scene`, `x_sub_view`, `x_session_scene` và `x_session_view` tương ứng chia group theo subject+scene, subject+camera, subject+scene+session và subject+camera+session. Số RGB và skeleton bằng nhau vì dùng cùng tập clip; IMU có ít dòng hơn do dữ liệu IMU được lọc theo file khả dụng và deduplicate theo physical event `(subject, scene, session, action)`, ưu tiên validation khi một event xuất hiện ở cả hai phía. Các manifest chỉ có train và validation, không tạo test nội bộ.

EDA x_sub_scene trên toàn train+val:

| Modality | Số dòng/clip |
|---|---:|
| RGB | 27,527 |
| Skeleton | 27,527 |
| IMU | 8,679 |

Mỗi modality có đủ 35 lớp. Tuy nhiên phân phối không cân bằng:

- Skeleton/RGB: khoảng 356–1,257 mẫu/lớp.
- IMU: khoảng 100–388 sự kiện/lớp.

Skeleton sequence length có median 183, trung bình 213.3 frame; phân vị 25/75 là 139/249 frame. Skeleton có 17 khớp COCO và confidence.

IMU có median 312 mẫu, trung bình 351.6 mẫu, và được giả định resample 50 Hz. Với giả định này, duration trung bình khoảng 7.03 giây.

RGB trong mẫu EDA có 1920×1080, FPS khoảng 29.95–29.97, và clip 1.77–22.32 giây.

Các hình dưới đây minh họa trực tiếp dữ liệu MMAct, gồm RGB frame, IMU sequence và skeleton pose.

**RGB**

![Ví dụ frame RGB MMAct](<outputs/eda/rgb/sample_frames.png>)

**IMU và Skeleton**

| IMU | Skeleton |
|---|---|
| ![Ví dụ tín hiệu IMU MMAct](<outputs/eda/imu/signals_per_class.png>) | ![Ví dụ skeleton MMAct](<outputs/eda/skeleton/sample_skeletons.png>) |

#### 3.1.2 MMAct untrimmed

Continuous windows:

| Thông số | Giá trị |
|---|---:|
| Window | 5 giây |
| Stride | 0.5 giây |
| Token | 8 |
| Train sessions | 463 |
| Validation sessions | 234 |
| Train windows | 233,608 |
| Validation windows | 109,928 |
| Skipped sessions | 9 do thiếu IMU |

Các window có token hoặc IMU invalid được loại. Nhãn token được suy ra từ overlap annotation. Cửa sổ không có target hợp lệ hoặc bị conflict giữa action/ignored interval được loại.

MMAct untrimmed không tự động có camera4 test. Camera4 là holdout bổ sung đang được chuẩn bị; chưa có metric test final.

### 3.2 CWV-HAR

CWV-HAR là bộ dữ liệu continuous tự thu gồm:

- 20 subject;
- 40 canonical sessions;
- 2 session cố định mỗi subject: `session_01` và `session_03`;
- 800 annotation action hợp lệ;
- 6 take invalid loại khỏi tập hợp lệ;
- 20 action + background;
- RGB, watch IMU và MediaPipe skeleton.

#### 3.2.0 Quy trình thu thập và xây dựng dataset

CWV-HAR được thu thập theo hai loại session:

- `session_01`: các action thuộc nhóm movement;
- `session_03`: các action thuộc nhóm gesture.

Theo protocol chuẩn, toàn bộ dataset dự kiến gồm 20 subject × 4 session × 20 action instance = 1,600 action instance; trong thực nghiệm thu hiện tại, mỗi action được thực hiện tối thiểu hai repetition và có thể làm lại sau lần đánh dấu invalid hoặc deviation. Session 01 và 02 chứa movement; session 03 và 04 chứa gesture. Action plan được sinh ngẫu nhiên nhưng deterministic theo seed 2026 và tách bằng `sequence_index`, không lặp action giống nhau ở hai vị trí kế tiếp.

![Sơ đồ mô phỏng luồng thu thập RGB, skeleton và IMU, đồng bộ rồi lưu thành dữ liệu đã căn chỉnh](<docs/Collect Data.png>)

*Hình: Luồng thu thập đa phương thức được mô phỏng từ camera và smartwatch đến bước đồng bộ, lưu trữ. Trong CWV-HAR hiện tại, skeleton được trích từ video RGB bằng MediaPipe; không sử dụng depth stream.*

Plan gồm 20 action chính thức:

| Nhóm | Action ID | Action |
|---|---:|---|
| Movement | 0–9 | standing, sitting, lying, walking, running, standing_up, sitting_down, jumping, turning, bending |
| Gesture | 10–19 | waving_hand, clapping, pointing, drinking, using_phone, picking_up, carrying_object, checking_time, pocket_out, pushing |

Đạo cụ phục vụ một phần action: ghế cho sitting/sitting_down/standing_up, thảm cho lying, cốc nước cho drinking, điện thoại cho using_phone, chai nước cho picking_up, hộp nhỏ cho carrying_object, đồng hồ cho checking_time và áo có túi cho pocket_out.

Mỗi subject thực hiện hai session. Dữ liệu raw được lưu theo subject/session:

```text
data/CWV-HAR/data/raw/subject_<id>/session_<id>/
├── video/<subject>_<session>.mp4
├── imu/<subject>_<session>_imu.csv
├── annotation/<subject>_<session>_annotation.csv
├── metadata/<subject>_<session>_metadata.json
└── action log
```

Quy trình chuẩn bị mỗi recording gồm:

1. ghi video RGB và lưu frame index/timestamp;
2. ghi watch IMU với timestamp UTC;
3. trích pose 33 landmark bằng MediaPipe Pose Landmarker Lite;
4. chiếu pose 33 xuống COCO-17;
5. ghi annotation interval cho từng action;
6. căn chỉnh/dữ liệu IMU theo timeline video;
7. phân loại session train/validation;
8. tạo clip array và continuous session files.

**Cấu hình camera và recording.**

- Collector kiểm tra camera trước buổi thu bằng camera index hoặc RTSP.
- Dataset chuẩn yêu cầu đầu ra 1280×720 và tối thiểu 25 fps thực; mục tiêu là 30 fps.
- Camera RTSP trong cấu hình sẵn có thể phát nguồn 2560×1440 và khoảng 20–21.5 fps; resize xuống 1280×720 không làm tăng FPS nguồn.
- Trong session, collector ghi video ở FPS cố định theo PC clock. Khi camera chậm hơn FPS chọn, frame được lặp và đánh dấu `dup=1`; khi camera nhanh hơn, frame thừa được bỏ. Frame CSV ghi `frame_idx`, `timestamp_utc_ms`, `capture_utc_ms` và `dup`.
- Frame đầu tiên trong video được dùng làm timestamp UTC bắt đầu; ghi ở codec MJPG hoặc `mp4v` tùy nguồn USB/RTSP.
- Phiên chỉ được xem là hoàn tất khi toàn bộ plan action đã có hai take hợp lệ; nếu bị abort hoặc có lỗi, session không được dùng làm dữ liệu chính thức.

**Cấu hình environment và sensor.**

- Collector ghi operator, location, lighting, floor, camera ID, camera height, distance và camera angle vào metadata.
- Môi trường thu theo paper là Lab 301, Đại Nam University; nền sàn gỗ; ghi trong điều kiện phòng trong nhà có ánh sáng đèn trần.
- Camera được đặt cao 2.5 m so với sàn và cách subject tối thiểu 1 m.
- CWV-HAR dùng custom-built smartwatch đeo ở cổ tay phải.
- Mỗi subject thực hiện 2 session; mỗi session có 2 trial, tạo 40 recording canonical.
- Subject cần đứng trong khung camera trước khi bắt đầu; vị trí, ánh sáng, đạo cụ và camera không được thay đổi tự ý trong buổi thu.
- Watch được đeo theo bên wrist khai báo (`left` hoặc `right`) và chỉ bắt đầu ghi khi watch có `imu_ready=true` và calibration xong.
- Watch chính là ESP32 với cảm biến QMI8658:
  - accel range: ±4 g;
  - gyro range: ±512 deg/s;
  - sample interval: 20 ms;
  - target: 50 Hz;
  - batch: 25 sample;
  - 200 sample calibration trong khoảng 2 giây;
  - dữ liệu dataset là raw accel/gyro, không lọc, không trừ offset.
- IMU CSV lưu `timestamp_utc_ms,t_ms,seq,ax,ay,az,gx,gy,gz,bpm,finger,imu_ok`.

Mỗi action có nhãn class, repetition và khoảng `start_ms/end_ms` trên timeline recording. Tất cả session canonical đều có final EAF và final CSV. Các draft EAF/CSV chỉ được giữ làm archive và không dùng để tính dataset aggregate.

**Synchronization.**

- RGB và annotation được mapping bằng frame index và UTC timestamp.
- Tham chiếu đồng hồ chung là PC `time.time()` UTC ms.
- Collector đo watch/PC clock offset bằng tối thiểu 15 ping đến endpoint `/time`, lấy mẫu RTT nhỏ nhất.
- Trước khi ghi action, hệ thống yêu cầu subject giơ tay watch và thực hiện đồng bộ bằng 3 vòng vung tay; sync cue được lưu trong metadata.
- Offset pre/post được ghi lại để báo clock drift.
- IMU được biểu diễn bằng UTC timestamp và giữ raw sensor `t_ms`, measurement và duplicate timestamp.
- Khi stream IMU bắt đầu sau video, timestamp được shift backward để căn thẳng video start.
- Sample IMU sau video end được trim.
- Không thêm frame, timestamp hoặc sensor sample nhân tạo để lấp gap.

**Annotation và quality control.**

- 806 dòng aggregate gồm 800 action hợp lệ và 6 take invalid.
- 6 take invalid được đánh dấu `nham` và được loại khỏi tập hợp lệ; không tự suy ra action thay thế.
- 800 action hợp lệ phân đều 40 instance/lớp trong 20 action.
- Operator đánh dấu action bằng hai mốc Enter: start và end. Sau đó action được phân loại `valid`, `invalid` hoặc `deviation`.
- Khoảng ống chờ giữa action được ghi là background trong draft ELAN.
- Draft ELAN có tiers `activity`, `action_instance`, `action_id`, `group` và `notes`; đây không phải ground truth cuối.
- Sau chỉnh boundary trong ELAN, final CSV/EAF được đồng bộ và kiểm tra action tier, overlap và missing action.
- 36/40 session pass strict QC; 4 session có known failure do gap hoặc coverage IMU.
- 134 warnings được ghi trong QC nhưng không đồng nghĩa với lỗi training.

**Lệnh QC.**

Sau thu, session được kiểm tra bằng:

```bash
python tools/verify_data.py data/raw/subject_001/session_01
```

QC kiểm tra metadata, resolution/FPS, frame count, duplicate frame, IMU coverage, sequence gap, timestamp monotonicity, annotation và missing ELAN.

Các thông tin sau chưa xuất hiện trong source hiện tại và không được suy đoán:

- camera model/lens;
- exact IMU/watch hardware model và kỹ thuật vị trí đeo;
- camera/IMU hardware synchronization;
- recruitment, ethics approval và informed consent;
- camera operator hoặc annotator/second-rater information.

#### 3.2.1 Split

| Split | Subjects | Sessions | Duration |
|---|---:|---:|---:|
| Train | 18, subject_003 đến subject_020 | 36 | 7,391.62 giây |
| Validation | subject_001, subject_002 | 4 | 957.15 giây |
| Test | Chưa định nghĩa trong split hiện tại | — | — |

Đây là split cross-session. Nó không phải cross-subject: validation chỉ gồm subject_001 và subject_002.

#### 3.2.2 RGB

- 170,455 frame RGB.
- Hầu hết 20 fps; riêng subject_014/session_01 là 19 fps và subject_018/session_01 là 21 fps.
- Resolution 1920×1080.
- Trong continuous pipeline, RGB được lấy 16 frame cho mỗi window/clip.

#### 3.2.3 Skeleton

- 33 landmark MediaPipe được chiếu xuống COCO-17.
- Dự án không coi đây là detector COCO độc lập.
- 165,158/170,455 frame có pose detection: 96.89%.
- 5,297 frame giữ no-detection entries thay vì bị loại.
- Skeleton data dùng 17 joint, 64 frame và stream `rich`.

#### 3.2.4 IMU

- Watch IMU raw: 426,793 sample.
- Sau alignment: 426,496 sample.
- IMU có 50 Hz.
- 297 sample bị trim sau video end.
- Ba session cần timestamp shift:
  - subject_011/session_03: -24 ms;
  - subject_017/session_03: -41 ms;
  - subject_020/session_03: -36 ms.

Policy alignment chỉ shift stream bắt đầu sau video và trim phần thừa sau video; không thêm timestamp hoặc sensor sample nhân tạo.

#### 3.2.5 Annotation

Annotation được lưu theo interval millisecond, class, repetition và UTC timestamp. Có 800 action hợp lệ và 6 invalid. Các interval invalid không được đổi thành lớp thay thế. Subject_003/session_01 giữ 48.42 giây gap giữa hai segment source; gap không được lấp bằng frame hoặc IMU nhân tạo.

QC hiện có:

- 36/40 session pass.
- 4 known failures.
- 134 warnings.

Các lỗi đã được giữ trong manifest thay vì sửa dữ liệu hay ghi pass.

#### Minh họa dữ liệu CWV-HAR

Ví dụ dưới đây được trích từ **subject_018/session_01**, action **walking**, timeline 30.658–37.869 giây. Session này có FPS video 21; frame RGB, pose skeleton và IMU raw đều được lấy trong cùng khoảng walking.

**RGB**

![Ví dụ frame RGB CWV-HAR](<outputs/eda/cwv_har/rgb_sample.png>)

**Skeleton và IMU**

| Skeleton | IMU |
|---|---|
| ![Ví dụ skeleton CWV-HAR](<outputs/eda/cwv_har/skeleton_sample.png>) | ![Ví dụ IMU CWV-HAR](<outputs/eda/cwv_har/imu_sample.png>) |

*Skeleton lấy 5 frame tại 643, 681, 719, 757 và 795 trong session; IMU hiển thị 361 sample trong khoảng walking 30.658–37.869 giây (50 Hz).*

### 3.3 UTD-MHAD

UTD-MHAD có 8 subject và 27 action:

| Split | Subject | Clips |
|---|---|---:|
| Train | 001, 003, 005, 007 | 431 |
| Validation | 002, 004, 006, 008 | 430 |
| Tổng | 8 | 861 |

Đây là split cross-subject `x_subject`. Không có subject trùng giữa train và validation.

#### 3.3.1 RGB

- 16 frame/clip.
- Resize 224×224.

#### 3.3.2 Skeleton

- 20 joint.
- XYZ 3 chiều.
- 861 clip đều chứa skeleton array `(T,20,3)`.
- T range: 41–125 frame.
- Median: 67 frame.
- Mean: 67.71 frame.
- P25/P75: 58/75 frame.
- Training dùng 64 frame sau resample.
- Stream: `joint_bone_motion_3d`.

#### 3.3.3 IMU

- 50 Hz.
- 6 kênh accelerometer/gyroscope.
- 861 clip đều có shape `(T,6)`.
- T range: 107–326 sample.
- Median: 177 sample.
- Mean: 180.76 sample.
- Duration 2.14–6.52 giây; trung bình 3.615 giây.

#### 3.3.4 Phân phối lớp

Các 27 lớp khá cân bằng:

- Train: 15 hoặc 16 clip/lớp.
- Validation: 15 hoặc 16 clip/lớp.

UTD-MHAD dùng clip-level evaluation. Không dùng pseudo-continuous sequences cho kết quả full hiện tại.

#### Minh họa dữ liệu UTD-MHAD

**RGB**

![Ví dụ frame RGB UTD-MHAD](<outputs/eda/utd_mhad/rgb_sample.png>)

**Skeleton và IMU**

| Skeleton | IMU |
|---|---|
| ![Ví dụ skeleton UTD-MHAD](<outputs/eda/utd_mhad/skeleton_sample.png>) | ![Ví dụ IMU UTD-MHAD](<outputs/eda/utd_mhad/imu_sample.png>) |

Sau khi hoàn tất EDA từng dataset, sơ đồ kiến trúc của hệ thống được trình bày bên dưới:

Pipeline nhận đầu vào ba modality, trích xuất đặc trưng, căn chỉnh 8 token, thực hiện temporal interaction rồi modality interaction, fusion đặc trưng, và cuối cùng tạo action/boundary output hoặc continuous segment.

---

## 4. Tiền xử lý dữ liệu

### 4.1 RGB

RGB được decode thành tensor frame. Với clip-level UTD:

- lấy 16 frame;
- resize 224;
- crop center;
- chuẩn hóa mean/std.

RGB backbone sinh đặc trưng temporal với width 512.

### 4.2 Skeleton

MMAct/CWV dùng skeleton COCO-17. UTD dùng skeleton 20 joint XYZ.

Chuỗi được chuẩn hóa/interpolate:

- target length 64;
- joint stream như rich hoặc joint-bone-motion-3D;
- skeleton backbone trả chuỗi feature width 256.

### 4.3 IMU

IMU được resample 50 Hz. MMAct/CWV dùng `gravity_jerk`, gồm 10 kênh. UTD dùng 6 kênh raw `(ax, ay, az, gx, gy, gz)`.

Chuỗi feature sau backbone có width 64.

### 4.4 Căn chỉnh modality

Với clip:

$$
\mathrm{clip\_id}_{rgb}
=\mathrm{clip\_id}_{sk}
=\mathrm{clip\_id}_{imu}
$$

Với continuous recording:

1. lấy cùng cửa sổ `[start,end]`;
2. cắt RGB theo timestamp/frame;
3. cắt skeleton theo frame;
4. cắt IMU theo 50 Hz;
5. các cửa sổ IMU không đủ valid mask hoặc không có target bị loại.

---

## 5. Kiến trúc đề xuất CTMF-Net

![Sơ đồ kiến trúc CTMF-Net](<docs/Kiến trúc tổng quan hệ thống.png>)

### 5.1 Encoder

Các backbone được sử dụng trong pipeline hiện tại:

| Modality | Backbone | Feature width |
|---|---|---:|
| RGB | MC3-18 | 512 |
| Skeleton | CTR-GCN Head | 256 |
| IMU | TCN | 64 |

Encoder không được fine-tune trong fusion mặc định.

### 5.2 Temporal Alignment

Với feature $F^m\in\mathbb R^{B\times T_m\times D_m}$:

$$
P^m=\mathrm{AdaptiveAvgPool}_K(F^m)\in\mathbb R^{B\times K\times D_m}
$$

$$
Z^m=\mathrm{Dropout}_{0.1}
\left(
\mathrm{LayerNorm}
\left(
\mathrm{Linear}_{D_m\rightarrow d}(P^m)
\right)
\right)
$$

Sau đó:

$$
X^m=Z^m+E_{\text{time}}+E^m_{\text{mod}},\qquad d=256,\ K=8.
$$

### 5.3 Temporal interaction

Trong cấu hình chính, temporal operator là causal convolution kernel 3:

$$
A^m=\mathrm{CConv}_{k=3}(X^m)
$$

$$
\widetilde X^m=
\mathrm{LN}(A^m+\mathrm{FFN}_t(A^m)).
$$

Causal convolution chỉ lấy token hiện tại và tối đa hai token trước đó.

### 5.4 Modality interaction

Modality operator M1 là cross-attention mỗi query modality chỉ attend hai modality còn lại:

$$
U^m_k=\{\widetilde X^n_k:n\in\mathcal S,n\ne m\}
$$

$$
M^m_k=
\mathrm{MHA}
\left(
\widetilde X^m_k,U^m_k,U^m_k
\right)
$$

$$
Y^m=\mathrm{LN}(M^m+\mathrm{FFN}_m(M^m)).
$$

Interaction factorized theo thứ tự temporal trước, modality sau.

### 5.5 Aggregation và residual

Với fixed equal-weight F2:

$$
H_k=\frac13\sum_m Y^m_k.
$$

Các biến thể:

| Variant | Ý nghĩa |
|---|---|
| F0 | concat rồi projection |
| F1 | direct sum |
| F2 | fixed weight |
| F3 | global learned weight |
| F4 | learned feature gate |
| F5 | quality/reliability gate |
| R0 | không residual mean |
| R1 | fixed modality mean residual |
| R2 | learned modality mean residual |

Cấu hình chính R0 không thêm residual mean branch.

---

## 6. Công thức tính toán từng bước

### 6.1 Action loss

Logit action:

$$
z^{act}_{j,k}\in\mathbb{R}^{C},
$$

Xác suất:

$$
p_{j,k}(c)
=
\frac{\exp\left(z^{act}_{j,k,c}\right)}
{\sum_{q=1}^{C}\exp\left(z^{act}_{j,k,q}\right)},
\qquad c\in\{1,\ldots,C\}.
$$

Cross-entropy:

$$
\mathcal{L}_{act}
=
\operatorname{mean}_{j,k}
\left(
-\log p_{j,k}\left(y_{jk}\right)
\right),
$$

Trong đó $y_{jk}\in\{1,\ldots,C\}\cup\{-100\}$ là token label; token có $y_{jk}=-100$ không tham gia loss.

### 6.2 Quy tắc action target cho continuous window

Mỗi token interval được chia tại annotation boundary và token boundary.

Mỗi subinterval thuộc một trong:

- background;
- một action class;
- ignored interval;
- hoặc nhiều action class đè nhau.

Target là class có tổng duration lớn nhất. Target trở thành `-100` nếu:

- không có known duration;
- nhiều class duration thắng cùng nhau;
- ignored duration >= winning known duration;
- token bị conflict/invalid.

Các token `-100` không tham gia action và boundary loss.

### 6.3 Boundary target

Với onset/offset:

$$
b_{jk1}=
\begin{cases}
1, & \text{nếu action start nằm trong } I_{jk};\\
0, & \text{ngược lại}.
\end{cases}
$$

$$
b_{jk2}=
\begin{cases}
1, & \text{nếu action end nằm trong } I_{jk};\\
0, & \text{ngược lại}.
\end{cases}
$$

Ignored interval không tạo boundary target.

Boundary logits:

$$
\hat b_{jkq}
=
\sigma\left(z^{bnd}_{jkq}\right)
=
\frac{1}{1+\exp\left(-z^{bnd}_{jkq}\right)},
\qquad q\in\{1,2\}.
$$

$$
\mathcal{L}_{bnd}
=
\operatorname{mean}_{j,k,q:\,y_{jk}\ne-100}
\left(
-b_{jkq}\log\hat b_{jkq}
-(1-b_{jkq})\log(1-\hat b_{jkq})
\right).
$$

Boundary loss không re-weight class.

### 6.4 Auxiliary loss

Ba auxiliary head nhận projected RGB, skeleton, IMU:

$$
\mathcal{L}_{aux}
=
\frac{1}{3}
\sum_{m\in\{\mathrm{rgb},\mathrm{skel},\mathrm{imu}\}}
\mathcal{L}_{\mathrm{CE}}
\left(
\hat z^m,\ y
\right).
$$

Clip label được dùng cho auxiliary head; trong continuous training, class target tương ứng window/clip cũng được dùng.

### 6.5 Objective tổng

$$
\mathcal{L}
=
\mathcal{L}_{act}
+0.2\mathcal{L}_{aux}
+\beta\mathcal{L}_{bnd}.
$$

- Continuous: $\beta=1$.
- Clip: $\beta=0$.
- Clip label được broadcast cho 8 token nếu không có token-target riêng.

### 6.6 Modality dropout

Independent mode:

$$
\mathrm{keep}_m\sim
\mathrm{Bernoulli}(1-p).
$$

Nếu mọi modality bị drop, giữ ít nhất một modality ngẫu nhiên.

One-modality-per-sample mode:

$$
P(\text{drop một modality})
=p.
$$

Nếu xảy ra, modality bị chọn đồng đều từ RGB/skeleton/IMU.

### 6.7 Continuous frame aggregation

Với token interval $I_{jk}$, frame n và overlap duration $\Delta_{jkn}$:

$$
P_n(c)
=
\frac{
\sum_{j,k}\Delta_{jkn}\,p_{jk}(c)
}{
\sum_{j,k}\Delta_{jkn}
},
\qquad
\sum_{c=1}^{C}P_n(c)=1.
$$

Trong đó $P_n(c)$ là xác suất action $c$ tại frame $n$, $\Delta_{jkn}$ là thời lượng overlap giữa token interval $I_{jk}$ và frame $n$, và mẫu không có overlap được bỏ qua.

Frame probability được temporally smooth bằng kernel 5 và averaging coefficient 0.8.

### 6.8 Segment decoding

Sau smoothing:

1. lấy frame argmax;
2. nối frame cùng class thành segment;
3. dùng sigmoid boundary score;
4. pool boundary score theo token;
5. pairing boundary threshold 0.5;
6. refine boundary trong ±0.3 giây;
7. loại segment ngắn hơn 0.3 giây;
8. áp dụng gap masking và linking.

## 7. Ví dụ video demo

Video dưới đây minh họa hành động **walking (đi bộ)**:

<p align="center">
  <img src="realtime_web/static/demo/cwv-sub18-walk-018.gif" alt="Demo walking" width="720">
</p>

[Mở hoặc tải video gốc WebM](realtime_web/static/demo/cwv-sub18-walk-018.webm)

Demo này dùng recording CWV-HAR subject 018 thuộc train split để minh họa output; video không đại diện cho kết quả validation hoặc test độc lập.

---

## 8. Kết quả thực nghiệm

Phần này trình bày lần lượt các kết quả trong paper: chọn encoder trên MMAct clipped, kết quả unimodal MMAct untrimmed, ablation fusion, đóng góp/robustness modality, đánh giá Cam4 và khả năng chạy lại kiến trúc trên CWV-HAR/UTD-MHAD.

### 8.1 Chọn encoder đơn modality trên MMAct clipped (RQ1)

18 cấu hình classifier được so sánh trên sáu validation protocol, seed 42. Bảng ghi Macro-F1 theo thang 0–1; thứ hạng chọn encoder dùng mean không trọng số trên sáu protocol.

| Modality | Model | Params (M) | x_scene | x_view | x_sub_scene | x_sub_view | x_session_scene | x_session_view |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| IMU | CNN-BiLSTM | 0.80 | 0.6581 | 0.8053 | 0.7813 | 0.6631 | 0.7898 | 0.7742 |
| IMU | CNN-BiLSTM-CBAM | 0.80 | 0.6752 | 0.7974 | 0.7785 | 0.6511 | 0.8181 | 0.7576 |
| IMU | TCN | 0.21 | **0.7251** | **0.8211** | 0.7999 | **0.6798** | **0.8240** | **0.7873** |
| IMU | Transformer | 0.40 | 0.6561 | 0.7511 | 0.7441 | 0.6398 | 0.7631 | 0.7149 |
| IMU | xTinyHAR | 0.09 | 0.5814 | 0.6806 | 0.6667 | 0.5722 | 0.6914 | 0.6425 |
| IMU | InceptionTime | 0.48 | 0.7244 | 0.8136 | **0.8034** | 0.6430 | 0.7974 | 0.7799 |
| IMU | FCKD | 0.30 | 0.6918 | 0.8009 | 0.7373 | 0.6690 | 0.7788 | 0.7666 |
| Skeleton | ST-GCN | 3.07 | **0.8599** | 0.7266 | 0.8848 | 0.8737 | 0.8991 | 0.8849 |
| Skeleton | MS-G3D | 0.73 | 0.8111 | 0.6661 | 0.7904 | 0.8244 | 0.8580 | 0.8351 |
| Skeleton | CTR-GCN | 1.43 | 0.8474 | 0.7352 | 0.8860 | 0.8775 | 0.9113 | 0.9048 |
| Skeleton | STA-GCN | 0.69 | 0.8257 | 0.6898 | 0.8660 | 0.8484 | 0.8850 | 0.8434 |
| Skeleton | CTR-GCN Head | 2.49 | 0.8467 | **0.7495** | **0.9089** | **0.8957** | **0.9252** | **0.9176** |
| RGB | R3D-18 | 33.18 | 0.8061 | **0.7850** | 0.8954 | 0.8873 | 0.9040 | 0.9056 |
| RGB | MC3-18 | 11.51 | 0.7882 | 0.7553 | 0.9014 | **0.9006** | **0.9224** | 0.9076 |
| RGB | S3D | 7.95 | 0.7253 | 0.7310 | 0.8759 | 0.8605 | 0.8931 | 0.8893 |
| RGB | MViTv2-S | 34.26 | **0.8192** | 0.7657 | **0.9018** | 0.8984 | 0.9131 | **0.9101** |
| RGB | VideoMAE | 86.25 | 0.7787 | 0.7376 | 0.8632 | 0.8645 | 0.8759 | 0.8710 |
| RGB | VideoMAE v2 | 21.89 | 0.7419 | 0.7176 | 0.8595 | 0.8672 | 0.8869 | 0.8770 |

Mean Macro-F1 tốt nhất theo modality là TCN 0.7729, CTR-GCN Head 0.8739 và MViTv2-S 0.8681. TCN và CTR-GCN Head dẫn 5/6 protocol trong modality tương ứng. Pipeline downstream dùng MC3-18 (mean 0.8626) thay MViTv2-S vì giảm tham số từ 34.26M xuống 11.51M, chỉ giảm 0.55 điểm phần trăm Macro-F1 theo mean protocol.

Sau screening, ba encoder được train lại trên MMAct untrimmed với seed 42, 43 và 44:

| Modality (encoder) | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| RGB (MC3-18) | 78.95 ± 0.51 | 71.77 ± 0.38 | 78.52 ± 0.46 |
| Skeleton (CTR-GCN Head) | 82.69 ± 0.42 | 78.35 ± 0.20 | 82.65 ± 0.33 |
| IMU (TCN) | 61.20 ± 3.66 | 62.06 ± 2.62 | 62.46 ± 4.08 |

### 8.2 Ablation fusion trên MMAct (RQ2)

Các ablation chạy trên validation windows MMAct, seed 42. Kết quả là token-level.

| Study | Variant | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---|---:|---:|---:|
| Attention | None | 80.75 | 71.30 | 79.64 |
| Attention | Temporal only | 81.85 | 73.32 | 80.65 |
| Attention | Modality only | 80.99 | 72.44 | 80.27 |
| Attention | Both | 81.77 | 73.59 | 80.98 |
| Temporal op. | Self-attention | 81.77 | 73.59 | 80.98 |
| Temporal op. | Causal attention | **81.99** | 73.65 | **81.16** |
| Temporal op. | Local attention | 81.21 | 71.97 | 80.13 |
| Temporal op. | Causal convolution | 81.68 | **74.04** | 80.99 |
| Modality op. | Self-attention | 81.77 | 73.59 | 80.98 |
| Modality op. | Cross-attention | 81.86 | **73.62** | 81.08 |
| Modality op. | Scalar gate | 81.86 | 73.24 | 80.82 |
| Fusion rule | Concatenation | 81.19 | 72.38 | 80.24 |
| Fusion rule | Fixed equal weights | 81.92 | **74.73** | **81.42** |
| Fusion rule | Global weights | **81.94** | 73.62 | 81.09 |
| Fusion rule | Feature gate | 81.75 | 73.85 | 81.03 |
| Fusion rule | Quality gate | 81.72 | 73.46 | 81.00 |

Bật đồng thời temporal và modality interaction đạt Macro-F1 73.59%, cao hơn 2.29 điểm phần trăm so với tắt cả hai nhánh. Causal convolution kernel 3 đạt Macro-F1 cao nhất trong các temporal operator (74.04%); cross-attention đạt Macro-F1 cao nhất trong các modality operator (73.62%). Fixed equal-weight fusion đạt Macro-F1 74.73% và Weighted-F1 81.42%. Cấu hình được chọn là 2 FTMT layers, causal convolution, cross-attention loại query modality khỏi keys/values, fixed weight (1/3) cho mỗi modality và không có residual mean branch.

### 8.3 Đóng góp modality và robustness (RQ3)

Thí nghiệm modality combination là window-level, dùng Base: self-attention cho temporal và modality, sum fusion. Base-MD có cùng topology và được train với modality dropout, chọn ngẫu nhiên một modality để zero trong 20% mẫu. Noise scale 0.2 hoặc xóa modality được áp dụng lên encoded features khi đánh giá.

| Model | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---:|---:|---:|
| RGB | 78.95 | 71.77 | 78.52 |
| Skeleton | 83.04 | **78.42** | **82.92** |
| IMU | 57.81 | 60.39 | 58.62 |
| RGB + Skeleton | 83.25 | 76.35 | 82.62 |
| RGB + IMU | 81.35 | 72.26 | 80.21 |
| RGB + Skeleton + IMU (Base) | **83.45** | 75.19 | 82.46 |

Skeleton là modality đơn mạnh nhất theo Macro-F1 (78.42%). Fusion ba modality đạt Accuracy cao nhất (83.45%) nhưng Macro-F1 75.19% vẫn thấp hơn skeleton-only; thêm RGB vào skeleton tăng Accuracy nhẹ nhưng giảm Macro-F1 từ 78.42% xuống 76.35%.

| Condition | Base Macro-F1 (%) | Base-MD Macro-F1 (%) | Gain (pp) |
|---|---:|---:|---:|
| Clean | 75.19 | 76.87 | +1.68 |
| RGB noise | 75.18 | 76.89 | +1.71 |
| Skeleton noise | 75.10 | 76.66 | +1.56 |
| IMU noise | 75.10 | 76.80 | +1.70 |
| RGB missing | 68.32 | 76.28 | +7.96 |
| Skeleton missing | 3.28 | 61.46 | +58.18 |
| IMU missing | 27.16 | 62.92 | +35.76 |

Feature noise ảnh hưởng nhỏ, trong khi missing modality làm Base giảm mạnh, đặc biệt khi thiếu skeleton. Base-MD cải thiện ở mọi điều kiện, nhưng Macro-F1 khi thiếu skeleton/IMU vẫn thấp hơn mức clean 76.87%. Với hai-modality model không có dropout: RGB+Skeleton đạt Macro-F1 5.57% khi thiếu RGB và 1.97% khi thiếu skeleton; RGB+IMU đạt 18.21% khi thiếu RGB và 1.97% khi thiếu IMU. Chưa có robustness result cho Skeleton+IMU.

### 8.4 Đánh giá Cam4 view-holdout trên MMAct

Validation-selected R0 RGB–skeleton–IMU được đánh giá trên 10 recording Cam4: 7,335 cửa sổ 5 giây, stride 0.5 giây; 128,404 frame, khoảng 71.4 phút; 4 subject, 3 scene và 35 action classes. Các recording ghi theo subject/scene/session. Mean là trung bình không trọng số qua 10 recording.

| Recording | GT Seg. | Pred. Seg. | Frame Acc. (%) | Segment P (%) | Segment R (%) | Segment F1@0.5 (%) | Mean IoU | Boundary F1@0.3s (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/1/1 | 26 | 35 | 84.42 | 62.86 | 84.62 | 72.13 | 0.800 | 39.34 |
| 1/1/2 | 26 | 31 | 82.36 | 70.97 | 84.62 | 77.19 | 0.790 | 35.09 |
| 1/1/3 | 26 | 28 | 78.79 | 57.14 | 61.54 | 59.26 | 0.710 | 12.96 |
| 1/3/1 | 7 | 25 | 80.20 | 26.09 | 85.71 | 40.00 | 0.823 | 23.73 |
| 1/3/2 | 7 | 16 | 82.09 | 50.00 | 85.71 | 63.16 | 0.813 | 15.79 |
| 1/3/3 | 7 | 15 | 73.67 | 33.33 | 57.14 | 42.11 | 0.843 | 21.05 |
| 1/4/1 | 28 | 35 | 85.58 | 42.86 | 53.57 | 47.62 | 0.778 | 23.81 |
| 11/1/1 | 28 | 33 | 86.95 | 63.64 | 75.00 | 68.85 | 0.794 | 24.59 |
| 17/1/1 | 28 | 44 | 90.25 | 50.00 | 78.57 | 61.11 | 0.865 | 31.94 |
| 18/3/3 | 7 | 9 | 81.19 | 62.50 | 71.43 | 66.67 | 0.719 | 20.00 |
| **Mean** | **19.0** | **27.1** | **82.55** | **51.94** | **73.79** | **59.81** | **0.794** | **24.83** |

Frame Accuracy là 82.55%, Segment F1@0.5 là 59.81%, mean IoU là 0.794 và Boundary F1@0.3s là 24.83%. Precision thấp hơn recall, đồng thời mô hình dự đoán trung bình 27.1 segment so với 19.0 ground-truth segment, phù hợp với hiện tượng over-segmentation.

Đây là đánh giá cross-camera sơ bộ, **không** phải test subject/session-independent: một số recording có subject, scene và session trùng với dữ liệu train từ Camera 1–3. Không diễn giải kết quả này là khả năng generalize sang subject hoặc session chưa thấy.

### 8.5 Đánh giá cross-dataset: CWV-HAR và UTD-MHAD (RQ4)

Cấu hình causal-convolution/cross-attention/fixed-weight, không modality dropout, được chạy lại trên bốn CWV-HAR validation sessions:

| Session | Frame Acc. (%) | Frame Macro-F1 (%) | Segment F1 (%) | tIoU (%) | Boundary F1 (%) |
|---|---:|---:|---:|---:|---:|
| subject_001/session_01 | 77.52 | 44.60 | 36.73 | 74.45 | 14.29 |
| subject_001/session_03 | 75.25 | 44.80 | 40.00 | 77.12 | 27.50 |
| subject_002/session_01 | 83.17 | 50.81 | 38.46 | 62.99 | 13.46 |
| subject_002/session_03 | 73.64 | 34.65 | 24.39 | 61.10 | 24.39 |
| **Mean** | **77.39** | **43.72** | **34.90** | **68.92** | **19.91** |

Mean segment precision/recall là 31.52%/40.00%; boundary precision/recall là 18.58%/21.88%. Duration-weighted frame Accuracy là 78.10%, background F1 là 85.00%. Session-level percentile bootstrap (1,000 resamples, seed 42) cho CI 95%: frame Accuracy [74.45, 81.19], Segment F1 [27.48, 39.23], Boundary F1 [13.87, 25.95]. Frame Macro-F1 thấp hơn Accuracy do tính đều trên 20 action; segment/boundary localization còn khó hơn classification frame.

Trên 430 clip validation UTD-MHAD, cùng topology fusion đạt:

| Metric | Kết quả (%) |
|---|---:|
| Accuracy | 81.16 |
| Macro-F1 | 81.22 |
| Weighted-F1 | 81.15 |

UTD-MHAD dùng split cross-subject và được train theo dataset này; đây là đánh giá khả năng chuyển kiến trúc sau khi train lại, không phải zero-shot transfer. Kết quả là clip-level, không đánh giá continuous localization/boundary.

## 9. Tái lập thí nghiệm

### 9.1 Cài đặt môi trường

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Môi trường chạy chuẩn trong repository:

- GPU: NVIDIA A30 24 GB
- CPU: Intel Xeon Silver 4210R, 40 logical CPUs
- RAM: 125 GiB
- OS: Debian 13
- Python: 3.13.5
- PyTorch: 2.11.0+cu128
- CUDA: 12.8
- AMP: bật

### 9.2 Tạo/MMAct manifest

```bash
python scripts/01_generate_protocol_manifests.py \
  --seed 42 --upload-complete
```

Output:

```text
data/processed/MMAct/manifests/protocols/<protocol>/rgb/
data/processed/MMAct/manifests/protocols/<protocol>/skeleton/
data/processed/MMAct/manifests/protocols/<protocol>/imu/
```

### 9.3 Chạy MMAct EDA

```bash
python scripts/03_run_eda.py \
  --protocol x_sub_scene \
  --subset all \
  --manifest-dir data/processed/MMAct/manifests/protocols \
  --classes-cfg configs/classes_mmact.yaml \
  --output-root outputs/eda
```

### 9.4 Chuẩn bị CWV-HAR

```bash
python scripts/21_prepare_cwv_har.py
python scripts/22_prepare_cwv_continuous.py
```

### 9.5 Chuẩn bị UTD-MHAD

```bash
python scripts/23_prepare_utd_mhad.py \
  --root data/UTD-MHAD \
  --rgb-frames 16 \
  --rgb-size 224
```

### 9.6 Train UTD modalities

```bash
python scripts/06_train_rgb.py \
  --protocol x_subject \
  --manifest-dir data/UTD-MHAD/derived/manifests/x_subject/rgb \
  --classes-cfg configs/utd_mhad/classes.yaml \
  --arch mc3_18 --seed 42

python scripts/05_train_skeleton.py \
  --protocol x_subject \
  --manifest-dir data/UTD-MHAD/derived/manifests/x_subject/skeleton \
  --classes-cfg configs/utd_mhad/classes.yaml \
  --arch ctrgcn_head --stream joint_bone_motion_3d --seed 42

python scripts/07_train_imu.py \
  --protocol x_subject \
  --manifest-dir data/UTD-MHAD/derived/manifests/x_subject/imu \
  --classes-cfg configs/utd_mhad/classes.yaml \
  --arch tcn --feature-set raw --seed 42
```

Sau đó tạo alignment:

```bash
ALIGN=data/UTD-MHAD/derived/manifests/x_subject/alignment
mkdir -p "$ALIGN"
cp data/UTD-MHAD/derived/manifests/x_subject/rgb/train.csv "$ALIGN/train.csv"
cp data/UTD-MHAD/derived/manifests/x_subject/rgb/val.csv "$ALIGN/val.csv"
```

### 9.7 Chạy UTD fusion full

```bash
python scripts/09_train_feature_fusion.py \
  --protocol x_subject \
  --manifest-dir data/UTD-MHAD/derived/manifests/x_subject/alignment \
  --rgb-run outputs/runs/rgb/20261227_121522_utd_mhad_x_subject_seed42 \
  --skeleton-run outputs/runs/skeleton/20261227_121058_utd_mhad_x_subject_seed42 \
  --imu-run outputs/runs/imu/20261227_121421_utd_mhad_x_subject_seed42 \
  --rgb-data-cfg configs/utd_mhad/data_rgb.yaml \
  --skeleton-data-cfg configs/utd_mhad/data_skeleton.yaml \
  --imu-data-cfg configs/utd_mhad/data_imu.yaml \
  --classes-cfg configs/utd_mhad/classes.yaml \
  --feature-set raw \
  --skeleton-stream joint_bone_motion_3d \
  --variant R0 \
  --selected-temporal-operator conv \
  --selected-modality-operator cross \
  --residual-base-operator fixed \
  --modality-dropout 0.0 \
  --seed 42 --epochs 40 --batch-size 64 \
  --num-workers 8 --patience 8 --ftmt-warmup-epochs 5 \
  --device cuda
```

Trong variant R0, truyền:

- `--selected-temporal-operator conv`
- `--selected-modality-operator cross`
- `--residual-base-operator fixed`

Run fusion được ghi dưới `outputs/runs/` (mặc định `outputs/runs`); checkpoint tốt nhất là `best.pt`, kèm `config.yaml`, log và metric của run. Feature cache được lưu riêng dưới `outputs/cache/`. Có thể đổi hai thư mục này bằng `--output-root` và `--feature-cache-root`. Các file trọng số (`*.pt`, `*.pth`, `*.ckpt`) bị Git ignore; cần lưu/chia sẻ riêng nếu muốn tái sử dụng checkpoint trên máy khác.

### 9.8 Lưu ý khi chạy lại

- Các lệnh phụ thuộc dữ liệu đã đặt đúng đường dẫn và manifest/checkpoint của bước trước; script không tự tải dataset.
- Đường dẫn `outputs/runs/...` trong ví dụ là run đã có trong workspace này. Khi chạy trên máy khác, thay bằng thư mục run được tạo ở bước train modality tương ứng.
- Nếu dùng CPU, truyền `--device cpu`; nếu GPU không đủ bộ nhớ, giảm `--batch-size` và điều chỉnh `--num-workers` theo máy.
- Thư viện video acceleration có thể phụ thuộc hệ điều hành, GPU và driver; CPU/OpenCV là đường chạy thay thế khi không có NVDEC.
- Để xem tùy chọn của một script, chạy `python scripts/<script>.py --help`.

## Giấy phép

Mã nguồn repository được phát hành theo [MIT License](LICENSE). Dữ liệu MMAct, UTD-MHAD và các tài sản bên thứ ba vẫn tuân theo điều khoản riêng của từng nguồn dữ liệu.
