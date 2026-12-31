# Hướng dẫn thu dataset Continuous HAR

Tài liệu này đi theo thứ tự một buổi thu: chọn loại buổi → chuẩn bị thiết bị → kiểm tra camera → xác nhận action plan → chạy collector → làm QC → hoàn thiện annotation.

## 1. Chọn nhánh cần chạy

Mỗi lần chạy `tools\collector.py` thu **một session của một subject**, gồm video liên tục, IMU liên tục và các action trong plan.

| Mục đích | Camera | Watch/IMU | Thư mục output |
|---|---|---|---|
| Thu dữ liệu nghiên cứu | RTSP hoặc USB, phải đạt chuẩn ở mục 3 | Watch thật đã kết nối/hiệu chuẩn | `data\raw` |
| Kiểm tra phần mềm/pipeline | RTSP hoặc USB | Mock watch (IMU tổng hợp) | `data\trial_*` |
| Chỉ xem hoặc đo camera | RTSP hoặc USB | Không cần watch | Chạy `tools\camera_diag.py` |

**Không đưa dữ liệu từ mock vào dataset nghiên cứu.** Không dùng `--no-watch` cho session dữ liệu chính thức cần đồng bộ IMU.

Protocol hiện tại có **20 subjects × 4 sessions × 20 action instance = 1.600 action instance hợp lệ dự kiến**:
      
| Session | Nhóm | Action ID |
|---|---|---|
| 1–2 | Movement | 0–9 |
| 3–4 | Gesture | 10–19 |

Mỗi action có 2 rep hợp lệ trong mỗi session. Một lượt `invalid` hoặc `deviation` cần làm lại, nên có thể có nhiều hơn 20 take/session. Không trộn session theo protocol số rep khác nhau; nếu đã thu theo protocol cũ 3 hoặc 5 rep, hỏi người phụ trách trước khi chuyển protocol.

## 2. Chuẩn bị máy tính và chọn watch

Mở PowerShell tại thư mục project:

```powershell
Set-Location "C:\Users\hoanp\OneDrive\Desktop\python\har"
$Python = "C:\Users\hoanp\AppData\Local\Programs\Python\Python312\python.exe"
& $Python --version
```

Thay `$Python` nếu Python nằm ở vị trí khác. Đóng Zoom, Teams, OBS và ứng dụng khác đang dùng camera; cố định vị trí camera, ánh sáng, khu vực diễn, đạo cụ và cách bố trí cho các buổi thu. Ghi operator, địa điểm, ánh sáng, sàn, chiều cao/khoảng cách/góc camera, bên đeo watch vào metadata.

### Nhánh A — Watch thật (dùng cho dữ liệu nghiên cứu)

Nạp firmware lên watch, kết nối watch và PC vào mạng có thể liên lạc. Đặt `$Watch` thành IP của watch:

```powershell
$Watch = "http://192.168.161.50"
Invoke-RestMethod "$Watch/status"
```

Status cần có `imu_ready: True` và `imu_calibrated: True`. Firmware phải gửi IMU tới **IP của PC thu dữ liệu**, cổng `5248` (`BACKEND_URL`). `$Watch` là địa chỉ của watch, không phải địa chỉ PC. Nếu không truy cập được status hoặc firmware chưa gửi tới đúng PC/cổng, xử lý kết nối trước khi thu.

### Nhánh B — Mock watch (chỉ kiểm tra phần mềm, không dùng dữ liệu thật)

Mở PowerShell thứ nhất và chạy mock server:

```powershell
Set-Location "C:\Users\hoanp\OneDrive\Desktop\python\har"
$Python = "C:\Users\hoanp\AppData\Local\Programs\Python\Python312\python.exe"
& $Python -m pip install Flask requests
& $Python "mock_watch.py" --host 127.0.0.1 --port 5000 `
  --backend-url "http://127.0.0.1:5248"
```

Chỉ cài Flask nếu Python báo thiếu package. Để server chạy trong terminal này. Mở PowerShell thứ hai:

```powershell
Set-Location "C:\Users\hoanp\OneDrive\Desktop\python\har"
$Python = "C:\Users\hoanp\AppData\Local\Programs\Python\Python312\python.exe"
$Watch = "http://127.0.0.1:5000"
Invoke-RestMethod "$Watch/status"
```

Mock phải báo `"synthetic_data": true`, `"imu_ready": true`, `"active": false`. Collector sẽ mở IMU receiver cổng 5248; không chạy nhiều collector cùng lúc trên cùng cổng. IMU của mock là dữ liệu tổng hợp 50 Hz, chỉ dùng test đường đi phần mềm, không dùng phân tích hay báo cáo nghiên cứu.

## 3. Kiểm tra camera và quyết định có được thu chính thức không

Chọn đúng **một** trong hai nhánh dưới đây. `tools\camera_diag.py` dùng để đo; collector dùng camera nguồn riêng theo mục 5.

### Nhánh A — Camera IP RTSP

Đặt URL RTSP trong biến môi trường PowerShell. Dùng URL đầy đủ có user/password của camera; không ghi mật khẩu vào mã nguồn/README hoặc gửi ảnh màn hình chứa URL:

```powershell
$env:CAMERA_RTSP_URL = "rtsp://admin:Fitdnu12@192.168.161.61:554/stream1"
& $Python "tools\camera_diag.py"
```

Nếu mật khẩu có ký tự đặc biệt, URL-encode mật khẩu. Có thể xóa biến sau khi dùng:

```powershell
Remove-Item Env:\CAMERA_RTSP_URL
```

Chẩn đoán RTSP đo luồng gốc, resize cục bộ 1920×1080, resize cục bộ 1280×720 và reader nền gần giống `VideoCapture` trong `tools\vison.py`. Mỗi phép đo ngắn khoảng 10 giây. Các phép resize chỉ thay kích thước trên PC, **không** đổi độ phân giải/FPS camera phát.

Kết quả gần nhất của camera hiện tại:

| Phép đo | Kết quả gần nhất |
|---|---:|
| Luồng gốc | 2560×1440; khoảng 20–21,5 FPS thực (camera báo 20 FPS) |
| Resize 1920×1080 | khoảng 21,5 FPS |
| Resize 1280×720 | khoảng 21,5 FPS |
| Reader nền | khoảng 21,5 FPS đọc; khoảng 21,6 FPS nhận |

`vison.py` từng hiển thị khoảng 13 FPS vì vòng lặp còn tính độ nét, vẽ chữ và gọi `imshow`/`waitKey`; con số đó khác với FPS camera/reader.

**Điều kiện hiện tại:** chuẩn dataset yêu cầu đầu ra `1280×720`, tối thiểu 25 FPS thực (mục tiêu 30). Camera IP đang dưới ngưỡng, nên chỉ chạy thử trong thư mục `data\trial_*`; **không thu session nghiên cứu chính thức bằng camera hiện tại**. Resize xuống 1280×720 không tăng FPS. Muốn thu chính thức, chỉnh stream camera/RTSP phụ để đạt chuẩn, chạy chẩn đoán lại và kiểm tra tốc độ ổn định.

### Nhánh B — Camera USB

USB camera được chọn theo OpenCV device index: `0` thường là camera mặc định, `1` là camera tiếp theo:

```powershell
& $Python "tools\camera_diag.py" --cam-index 0
```

Chỉ dùng cho dữ liệu nghiên cứu nếu đo được `1280×720` và ít nhất 25 FPS thực. Nếu cần, thử index `1`, `2`, ...; collector mặc định dùng backend `auto` (Windows thử DirectShow rồi OpenCV auto). Kiểm tra từng backend bằng `--camera-backend dshow`, `msmf` hoặc `any` trong collector.

Nếu độ phân giải/FPS không đạt, dừng và xử lý thiết bị/driver/ánh sáng/exposure rồi đo lại. Không bỏ qua cảnh báo collector cho dữ liệu chính thức.

## 4. Xác nhận action plan

Plan hiện tại nằm ở:

```text
data\plans\session_action_plan.csv
```

Plan có 1.600 dòng dữ liệu (cộng header), gồm 20 subjects × 4 sessions × 20 action instance. Mỗi subject/session có 20 dòng: 10 action theo nhóm session × 2 rep. Đã bắt đầu thu thì không sinh lại plan hoặc đổi seed, để các session tiếp tục dùng đúng thứ tự đã lưu.

Kiểm tra tổng dòng và in thứ tự của subject/session sắp thu:

```powershell
$Plan = Import-Csv "data\plans\session_action_plan.csv"
if ($Plan.Count -ne 1600) { throw "Plan cần 1600 dòng, hiện có $($Plan.Count)." }

$SubjectId = "subject_001"
$SessionId = "session_01"
$Plan |
  Where-Object { $_.subject_id -eq $SubjectId -and $_.session_id -eq $SessionId } |
  Sort-Object { [int]$_.sequence_index } |
  Format-Table sequence_index, action_id, action_name, rep -AutoSize
```

Thay subject/session theo buổi thu. Thực hiện theo `sequence_index` tăng dần, **không theo action ID**. Thứ tự được xáo trộn và khác nhau theo subject/session; collector đọc plan, sắp theo `sequence_index` và xác nhận mỗi action có đủ 2 rep.

### Bảng action plan tham khảo — subject_001

Các bảng dưới đây theo đúng thứ tự `sequence_index` trong plan hiện tại cho `subject_001`. Thứ tự của subject khác có thể khác; trước mỗi buổi thu vẫn phải xác nhận plan đúng subject/session ở trên. Dấu `—` nghĩa là plan không yêu cầu đạo cụ.

#### Session 01 — Movement

| Thứ tự | ID | Action | Nghĩa tiếng Việt | Lần | Cần chuẩn bị |
|---:|---:|---|---|---:|---|
| 1 | 07 | JUMPING | Nhảy | 1 | — |
| 2 | 08 | TURNING | Xoay người | 1 | — |
| 3 | 02 | LYING | Nằm | 1 | Thảm |
| 4 | 01 | SITTING | Ngồi | 1 | Ghế |
| 5 | 05 | STANDING_UP | Đứng lên | 1 | Ghế |
| 6 | 01 | SITTING | Ngồi | 2 | Ghế |
| 7 | 07 | JUMPING | Nhảy | 2 | — |
| 8 | 03 | WALKING | Đi bộ | 1 | — |
| 9 | 09 | BENDING | Cúi gập người | 1 | — |
| 10 | 05 | STANDING_UP | Đứng lên | 2 | Ghế |
| 11 | 00 | STANDING | Đứng | 1 | — |
| 12 | 04 | RUNNING | Chạy | 1 | — |
| 13 | 00 | STANDING | Đứng | 2 | — |
| 14 | 03 | WALKING | Đi bộ | 2 | — |
| 15 | 06 | SITTING_DOWN | Ngồi xuống | 1 | Ghế |
| 16 | 04 | RUNNING | Chạy | 2 | — |
| 17 | 08 | TURNING | Xoay người | 2 | — |
| 18 | 02 | LYING | Nằm | 2 | Thảm |
| 19 | 06 | SITTING_DOWN | Ngồi xuống | 2 | Ghế |
| 20 | 09 | BENDING | Cúi gập người | 2 | — |

#### Session 02 — Movement

| Thứ tự | ID | Action | Nghĩa tiếng Việt | Lần | Cần chuẩn bị |
|---:|---:|---|---|---:|---|
| 1 | 08 | TURNING | Xoay người | 1 | — |
| 2 | 00 | STANDING | Đứng | 1 | — |
| 3 | 02 | LYING | Nằm | 1 | Thảm |
| 4 | 07 | JUMPING | Nhảy | 1 | — |
| 5 | 01 | SITTING | Ngồi | 1 | Ghế |
| 6 | 07 | JUMPING | Nhảy | 2 | — |
| 7 | 01 | SITTING | Ngồi | 2 | Ghế |
| 8 | 09 | BENDING | Cúi gập người | 1 | — |
| 9 | 03 | WALKING | Đi bộ | 1 | — |
| 10 | 05 | STANDING_UP | Đứng lên | 1 | Ghế |
| 11 | 00 | STANDING | Đứng | 2 | — |
| 12 | 05 | STANDING_UP | Đứng lên | 2 | Ghế |
| 13 | 06 | SITTING_DOWN | Ngồi xuống | 1 | Ghế |
| 14 | 04 | RUNNING | Chạy | 1 | — |
| 15 | 09 | BENDING | Cúi gập người | 2 | — |
| 16 | 06 | SITTING_DOWN | Ngồi xuống | 2 | Ghế |
| 17 | 03 | WALKING | Đi bộ | 2 | — |
| 18 | 04 | RUNNING | Chạy | 2 | — |
| 19 | 02 | LYING | Nằm | 2 | Thảm |
| 20 | 08 | TURNING | Xoay người | 2 | — |

#### Session 03 — Gesture

| Thứ tự | ID | Action | Nghĩa tiếng Việt | Lần | Cần chuẩn bị |
|---:|---:|---|---|---:|---|
| 1 | 10 | WAVING_HAND | Vẫy tay | 1 | — |
| 2 | 13 | DRINKING | Uống nước | 1 | Cốc nước |
| 3 | 17 | CHECKING_TIME | Xem giờ | 1 | Đồng hồ đeo tay |
| 4 | 12 | POINTING | Chỉ tay | 1 | — |
| 5 | 17 | CHECKING_TIME | Xem giờ | 2 | Đồng hồ đeo tay |
| 6 | 15 | PICKING_UP | Nhặt chai nước lên | 1 | Chai nước |
| 7 | 14 | USING_PHONE | Sử dụng điện thoại | 1 | Điện thoại |
| 8 | 15 | PICKING_UP | Nhặt chai nước lên | 2 | Chai nước |
| 9 | 19 | PUSHING | Đẩy | 1 | — |
| 10 | 18 | POCKET_OUT | Lấy vật ra khỏi túi áo | 1 | Áo có túi |
| 11 | 16 | CARRYING_OBJECT | Mang/xách đồ vật | 1 | Hộp nhỏ |
| 12 | 14 | USING_PHONE | Sử dụng điện thoại | 2 | Điện thoại |
| 13 | 10 | WAVING_HAND | Vẫy tay | 2 | — |
| 14 | 19 | PUSHING | Đẩy | 2 | — |
| 15 | 11 | CLAPPING | Vỗ tay | 1 | — |
| 16 | 12 | POINTING | Chỉ tay | 2 | — |
| 17 | 16 | CARRYING_OBJECT | Mang/xách đồ vật | 2 | Hộp nhỏ |
| 18 | 18 | POCKET_OUT | Lấy vật ra khỏi túi áo | 2 | Áo có túi |
| 19 | 11 | CLAPPING | Vỗ tay | 2 | — |
| 20 | 13 | DRINKING | Uống nước | 2 | Cốc nước |

#### Session 04 — Gesture

| Thứ tự | ID | Action | Nghĩa tiếng Việt | Lần | Cần chuẩn bị |
|---:|---:|---|---|---:|---|
| 1 | 17 | CHECKING_TIME | Xem giờ | 1 | Đồng hồ đeo tay |
| 2 | 12 | POINTING | Chỉ tay | 1 | — |
| 3 | 15 | PICKING_UP | Nhặt chai nước lên | 1 | Chai nước |
| 4 | 18 | POCKET_OUT | Lấy vật ra khỏi túi áo | 1 | Áo có túi |
| 5 | 19 | PUSHING | Đẩy | 1 | — |
| 6 | 16 | CARRYING_OBJECT | Mang/xách đồ vật | 1 | Hộp nhỏ |
| 7 | 18 | POCKET_OUT | Lấy vật ra khỏi túi áo | 2 | Áo có túi |
| 8 | 14 | USING_PHONE | Sử dụng điện thoại | 1 | Điện thoại |
| 9 | 13 | DRINKING | Uống nước | 1 | Cốc nước |
| 10 | 16 | CARRYING_OBJECT | Mang/xách đồ vật | 2 | Hộp nhỏ |
| 11 | 17 | CHECKING_TIME | Xem giờ | 2 | Đồng hồ đeo tay |
| 12 | 15 | PICKING_UP | Nhặt chai nước lên | 2 | Chai nước |
| 13 | 10 | WAVING_HAND | Vẫy tay | 1 | — |
| 14 | 14 | USING_PHONE | Sử dụng điện thoại | 2 | Điện thoại |
| 15 | 11 | CLAPPING | Vỗ tay | 1 | — |
| 16 | 19 | PUSHING | Đẩy | 2 | — |
| 17 | 12 | POINTING | Chỉ tay | 2 | — |
| 18 | 13 | DRINKING | Uống nước | 2 | Cốc nước |
| 19 | 10 | WAVING_HAND | Vẫy tay | 2 | — |
| 20 | 11 | CLAPPING | Vỗ tay | 2 | — |

## 5. Chạy collector — chọn đúng nhánh camera

Một lần chạy collector thu trọn một session. Dùng `$Python` và `$Watch` từ mục 2, kiểm tra status watch trước khi thu. Thay thông tin người vận hành và setup bằng dữ liệu thật.

### Nhánh A — RTSP

Đặt `$env:CAMERA_RTSP_URL` như mục 3. Bỏ `--cam-index`; collector sẽ dùng URL từ biến môi trường. Lệnh **thử** dưới đây lưu riêng, không đưa dữ liệu chưa đạt chuẩn vào raw:

```powershell
& $Python "tools\collector.py" `
  --watch $Watch `
  --subject 1 --session 1 `
  --out "data\trial_ipcam" `
  --operator "Nguyễn Quang Vinh" `
  --location "Phòng Lab 301" `
  --lighting "Đèn phòng" `
  --floor "Sàn gỗ" `
  --camera-id "ipcam-01" `
  --camera-height-m 2.5 `
  --camera-distance-m 4.0 `
  --camera-angle-deg 0 `
  --wrist right `
  --width 1920 --height 1080 --fps 30
```

Collector nhận RTSP qua FFmpeg, đo FPS khoảng 5 giây, resize frame về độ phân giải đầu ra và ghi metadata `source_type`, `source_resolution`, `source_fps_reported`, `fps_measured_capture`, số frame lặp/lỗi đọc; không lưu URL/mật khẩu. Nếu FPS dưới 25 hoặc độ phân giải không khớp, collector cảnh báo và hỏi xác nhận. Với camera hiện tại, chỉ xác nhận tiếp tục trong thư mục thử nghiệm, không ghi vào `data\raw`.

Muốn thu chính thức bằng RTSP chỉ sau khi nguồn đạt chuẩn. Khi đó đổi `--out "data\raw"` sau khi đã xác nhận camera đạt FPS/độ phân giải trong một phép thử riêng, pipeline video/IMU đã được kiểm tra và người phụ trách chấp thuận cấu hình.

### Nhánh B — USB

Chỉ khi USB camera đã đạt chuẩn ở mục 3, dùng lệnh này cho session chính thức:

```powershell
& $Python "tools\collector.py" `
  --watch $Watch `
  --subject 1 --session 1 `
  --out "data\raw" `
  --operator "Tên người vận hành" `
  --location "Phòng thu" `
  --lighting "Đèn phòng" `
  --floor "Sàn gạch" `
  --camera-id "usb-cam-01" `
  --camera-height-m 1.5 `
  --camera-distance-m 4.0 `
  --camera-angle-deg 0 `
  --wrist left `
  --cam-index 0 `
  --width 1280 --height 720 --fps 30
```

Thay `--cam-index` bằng index đã đo. Không truyền đồng thời URL RTSP và `--cam-index`. Không thêm `--preview` khi không cần preview.

### Nhánh C — thử với mock watch

Chỉ trong terminal thứ hai khi mock server đang chạy. Dùng một thư mục riêng và camera đã kết nối; ví dụ RTSP thì đặt `$env:CAMERA_RTSP_URL` trước:

```powershell
& $Python "tools\collector.py" `
  --watch $Watch `
  --subject 20 --session 1 `
  --out "data\trial_mock" `
  --operator "Mock test" `
  --location "Lab test" `
  --lighting "Đèn phòng" --floor "Sàn test" `
  --camera-id "trial-camera" `
  --camera-height-m 1.5 --camera-distance-m 4.0 --camera-angle-deg 0 `
  --wrist left `
  --width 1280 --height 720 --fps 30
```

Thêm `--cam-index 0` nếu thử USB; nếu thử RTSP thì không thêm `--cam-index`. Thực hiện một action test, sau đó tại prompt action kế tiếp nhập `q` và xác nhận dừng. `aborted_early` và thiếu action hợp lệ là kết quả dự kiến của test ngắn. Dữ liệu mock không được chuyển vào `data\raw`.

## 6. Thực hiện session

Trước khi nhấn Enter để bắt đầu:

1. Xác nhận subject/session, nhóm action, output, plan và thứ tự action; chuẩn bị các đạo cụ collector liệt kê.
2. Xác nhận camera mở đúng nguồn và độ phân giải; dữ liệu chính thức cần 1280×720 và tối thiểu 25 FPS capture thực.
3. Với watch thật, xác nhận IMU sẵn sàng/đã hiệu chuẩn và đồng hồ đã được đồng bộ. Nếu lỗi, dừng xử lý trước khi ghi.
4. Đưa subject vào khung hình, đeo watch đúng bên đã khai báo.

Sau khi nhấn Enter:

1. Subject giơ tay đeo watch lên; operator xác nhận prompt đồng bộ. Sau đếm ngược, subject vung tay mạnh 3 lần khi collector báo.
2. Không còn background đầu/cuối cố định theo mặc định. Ngay sau sync, collector hiện action đầu tiên; video/IMU vẫn ghi liên tục.
3. Làm action theo plan, mỗi instance:
   - Chờ tới khi subject sẵn sàng; nhấn Enter **một lần** để bắt đầu tính thời gian action.
   - Subject thực hiện trọn action; chỉ nhấn Enter lần nữa **sau khi đã hoàn tất** để kết thúc mốc action.
   - Không nhấn/paste nhiều Enter liên tiếp. Nếu mốc kết thúc cách mốc bắt đầu dưới 0,1 giây, collector không lưu ngay: gõ `CHAPNHAN` để xác nhận một action thật sự ngắn hoặc nhấn Enter để bỏ mốc và thực hiện lại.
   - Đánh giá: Enter = đạt; `n` = đạt có ghi chú; `i` = không đạt, làm lại; `d` = thực hiện nhầm action, nhập ID thực tế.
   - Chỉ đánh dấu valid nếu action và dữ liệu đúng; đảm bảo mỗi action có 2 lượt hợp lệ.
   - Sau khi đánh giá, để subject nghỉ/chuẩn bị tùy ý. Khoảng từ lúc action kết thúc đến lần nhấn Enter tiếp theo được ghi liên tục và xem là `background`; không cần bấm Enter để kết thúc khoảng background.
4. Sau action cuối, collector dừng theo flow hiện tại; không chờ background cuối cố định theo mặc định. Nếu dự án cần khoảng đo background đầu/cuối, có thể đặt `--bg-start-sec`/`--bg-end-sec` lớn hơn 0 một cách chủ động.
5. Đợi collector dừng và báo summary/lưu xong trước khi đóng terminal, rút camera hoặc tắt watch.

`q` tại prompt bắt đầu action hoặc Ctrl+C sẽ kết thúc sớm, session được đánh dấu `aborted_early`; không dùng làm session hoàn chỉnh. Không dùng `q`/Ctrl+C để kết thúc buổi thu chính thức. Mốc Enter của operator chỉ là annotation nháp; ground truth phải được kiểm tra/chỉnh trong ELAN.

## 7. Kiểm tra dữ liệu sau mỗi session (QC)

Ví dụ QC subject 1/session 1:

```powershell
& $Python "tools\verify_data.py" "data\raw\subject_001\session_01"
```

Với dữ liệu test, thay đường dẫn bằng `data\trial_ipcam\subject_001\session_01` hoặc thư mục test tương ứng.

Trước khi nhận session chính thức, kiểm tra:

- Collector kết thúc `completed`, không phải `aborted_early` hoặc `error`.
- MP4 mở được, đúng cấu hình đã được phê duyệt; video đầu ra mặc định 1280×720.
- `fps_measured_capture` trong metadata đạt ít nhất 25; kiểm tra frame lặp và `read_failures`. Video MP4 được ghi CFR; có thể lặp frame khi camera nguồn chậm.
- Với RTSP, `source_resolution`/`source_fps_reported` là thông số nguồn; `resolution` là kích thước MP4 sau resize. Resize không nâng FPS nguồn.
- Có CSV frame, số dòng khớp gần đúng số frame video.
- IMU có timestamp tăng đúng thứ tự, tốc độ ít nhất 45 mẫu/giây, mất dưới 2%, phủ toàn bộ thời lượng video.
- Có sync event; xem clock drift (cảnh báo nếu trị tuyệt đối trên 50 ms) và RTT (trên 80 ms cần xem xét mạng).
- Có đủ 20 lượt `valid`: 10 action của nhóm session × 2 rep; annotation có thời lượng dương, không chồng lấn và nằm trong video.
- Metadata có operator, môi trường và thông số camera.
- Xem cảnh báo độ dài video (dưới 6 phút hoặc trên 20 phút) và frame lặp trên 15%; đánh giá theo nội dung thực tế.

QC có thể in `PASS` khi không có lỗi nhưng vẫn còn cảnh báo. Đọc và xử lý từng cảnh báo; riêng FPS dưới 25 vẫn không đạt yêu cầu thu chính thức dù kết quả in `PASS`.

## 8. File đầu ra, annotation và lưu trữ

Với subject 1/session 1, collector tạo thư mục `data\raw\subject_001\session_01\`:

| Đường dẫn | Nội dung |
|---|---|
| `video\subject_001_session_01.mp4` | Video session liên tục |
| `video\subject_001_session_01_frames.csv` | Timestamp từng frame và thông tin frame lặp |
| `imu\subject_001_session_01_imu.csv` | Mẫu IMU và timestamp |
| `metadata\subject_001_session_01_metadata.json` | Camera, IMU, môi trường, đồng bộ và thống kê |
| `metadata\subject_001_session_01_plan.csv` | Plan đã dùng trong session |
| `subject_001_session_01_action_log.csv` | Take và đánh giá operator |
| `log.txt` | Toàn bộ thông báo stdout/stderr của collector trong quá trình chạy; nếu chạy lại, log được nối thêm, không ghi đè |
| `annotation\subject_001_session_01_annotation_draft.csv` | Annotation nháp |
| `annotation\subject_001_session_01_draft.eaf` | EAF nháp; tier `activity` có background/chuyển tiếp |

`log.txt` được ghi đồng thời ra màn hình và lưu trong thư mục session; URL RTSP được che nếu xuất hiện trong thông báo lỗi.

Sau QC, mở `annotation\subject_NNN_session_SS_draft.eaf` bằng ELAN:

1. Đối chiếu action trong video, chỉnh chính xác thời gian bắt đầu/kết thúc.
2. Kiểm tra ID/tên action và số rep; mốc operator chỉ là tham khảo.
3. Rà tier `activity`; thời gian nghỉ/chuyển tiếp là `background`. Kiểm tra các lượt invalid để không gộp nhầm vào background.
4. Lưu EAF hoàn chỉnh thành `subject_NNN_session_SS.eaf` trong cùng thư mục.
5. Giữ raw video, IMU, metadata, action log, plan và bản EAF cuối; sao lưu session sau QC.

`*_annotation_draft.csv` và EAF draft chỉ là nháp. QC có thể cảnh báo nếu chưa có EAF cuối.

ELAN **không tự cập nhật** CSV khi bạn sửa thời gian. Sau khi chỉnh, chạy công cụ đồng bộ để xuất mốc từ tier `action_instance` sang CSV. Hãy đảm bảo các tier `activity`, `action_id`, `group` cũng được căn khớp với `action_instance` trong ELAN; công cụ sẽ cảnh báo nếu các tier này còn mốc cũ.

Với EAF nháp:

```powershell
& $Python "tools\sync_elan_annotation.py" `
  --session-dir "data\raw\subject_001\session_01"
```

Mặc định công cụ chọn EAF nháp nếu chưa có EAF chính thức, đọc CSV nháp và tạo `subject_001_session_01_annotation_draft_synced.csv`. Bản này vẫn là nháp và không được QC dùng làm annotation chính thức.

Khi đã kiểm tra xong, trong ELAN dùng **Save As** lưu thành `subject_001_session_01.eaf`, rồi chạy lại lệnh đồng bộ. Công cụ sẽ tạo `subject_001_session_01_annotation.csv`; `verify_data.py` sẽ ưu tiên CSV chính thức này khi QC. Nếu file đầu ra đã tồn tại, công cụ dừng để tránh ghi đè; chỉ thêm `--overwrite` khi chủ động cập nhật file.

Công cụ giữ các cột thông tin khác từ CSV nguồn, cập nhật `start_ms`, `end_ms`, `duration_ms` và thời gian UTC dựa trên timestamp của frame đầu video. Nó kiểm tra đủ các action hợp lệ/deviation, không trùng instance/rep, khoảng thời gian dương, không chồng lấn và tier liên quan. Các file EAF/CSV nguồn không bị sửa.

### Trích xuất skeleton MediaPipe từ video

Extractor dùng MediaPipe Pose Landmarker, xử lý từng frame trong MP4 20 FPS và đối chiếu với `*_frames.csv`. Không bỏ frame có `dup=1`; frame không phát hiện người vẫn có khóa frame với object rỗng. Kết quả gồm cả 33 landmark MediaPipe và bộ COCO-17 được quy đổi từ 33 điểm đó; tọa độ `(x, y)` là pixel trong ảnh gốc.

Lưu ý: COCO-17 ở đây là **phép chiếu từ MediaPipe**, không phải kết quả OpenPifPaf gốc của MMAct. Giá trị thứ ba lấy từ `visibility` (nếu thiếu thì dùng `presence`, rồi 0); cách tính confidence khác OpenPifPaf. Không trộn hai nguồn trong cùng một tập mà không ghi nhận khác biệt model.

Lưu ý: extractor kiểm tra MP4 ở 20 FPS theo yêu cầu xử lý hiện tại, trong khi QC thu chính thức ở mục 7 vẫn yêu cầu FPS capture thực ít nhất 25. Video 20 FPS có thể trích xuất pose nhưng chưa đạt điều kiện QC chính thức đó.

MediaPipe hỗ trợ Windows và Python 3.9–3.14 theo hướng dẫn cài đặt hiện tại. Cài trong đúng môi trường Python:

```powershell
& $Python -m pip install mediapipe
```

Cần tải model task một lần:

```powershell
New-Item -ItemType Directory -Force "models" | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" `
  -OutFile "models\pose_landmarker_lite.task"
```

Chạy thử 400 frame đầu (20 giây) của `subject_001/session_01` vào thư mục preview. 20 frame đầu có thể chỉ là đoạn background, chưa có người để kiểm tra pose:

```powershell
& $Python "tools\extract_skeleton.py" `
  --session-dir "data\raw\subject_001\session_01" `
  --max-frames 400 `
  --output-root "data\processed_preview"
```

`--max-frames` chỉ dùng để kiểm tra cài đặt/model; metadata sẽ có `"complete": false`, không dùng làm dữ liệu hoàn chỉnh. Sau khi kiểm tra kết quả, trích xuất toàn bộ session:

```powershell
& $Python "tools\extract_skeleton.py" `
  --session-dir "data\raw\subject_001\session_01" `
  --output-root "data\processed"
```

Hoặc chạy lần lượt tất cả thư mục `subject_NNN\session_SS` chuẩn bên dưới `data\raw`:

```powershell
& $Python "tools\extract_skeleton.py" --all `
  --input-root "data\raw" `
  --output-root "data\processed"
```

Mặc định dùng model `pose_landmarker_lite.task` và phát hiện tối đa một người mỗi frame. Dùng `--max-poses N` nếu video có nhiều người cần giữ. Script từ chối video không báo 20 FPS (sai số tối đa 0,1 FPS), số frame không khớp CSV, hoặc output đã tồn tại. Nếu một video hiện có lệch 20 FPS nhưng vẫn cần xử lý, có thể thêm `--allow-non-20-fps`; script giữ nguyên mọi frame, không nội suy/resample, và ghi rõ FPS thật trong metadata. Chỉ thêm `--overwrite` khi chủ động muốn thay output cũ.

Output nằm ngoài raw, ví dụ:

```text
data\processed\subject_001\session_01\skeleton\
├── subject_001_session_01_pose.json
├── subject_001_session_01_pose33.json
├── subject_001_session_01_pose_frames.csv
└── subject_001_session_01_pose_metadata.json
```

`*_pose.json` lưu COCO-17 (17 × `(x,y,visibility)`); `*_pose33.json` lưu đủ 33 điểm MediaPipe. Thứ tự keypoint và ý nghĩa confidence được ghi trong metadata. `frame00001` ứng với `frame_idx=0`; sidecar `*_pose_frames.csv` giữ timestamp, cờ frame lặp và số người. Metadata ghi model, phiên bản MediaPipe, độ phân giải, FPS và trạng thái đầy đủ. Skeleton là kết quả suy luận tự động, chưa manual-check; cần xem lại pose lỗi/nhầm người trước khi đưa vào dataset cuối.

### Cắt một action và lưu video skeleton overlay

Sau khi đã có pose JSON, dùng `instance_id` trong annotation CSV để cắt đúng một lượt action. Mặc định script dùng annotation chính thức nếu có, nếu không thì dùng CSV nháp; mốc thời gian được quy về frame theo timestamp trong pose sidecar.

Ví dụ cắt action đầu tiên (`001`, jumping rep 1) của `subject_001/session_01` từ preview 400 frame:

```powershell
& $Python "tools\visualize_skeleton_action.py" `
  --session-dir "data\raw\subject_001\session_01" `
  --instance-id 001 `
  --pose-dir "data\processed_preview_action\subject_001\session_01\skeleton" `
  --output-dir "data\processed_preview_action\subject_001\session_01\visualizations"
```

Sau khi đã trích xuất pose đầy đủ vào `data\processed`, bỏ `--pose-dir` và `--output-dir` để dùng mặc định. Script tạo hai clip MP4 cùng đoạn hành động: một clip vẽ 33 landmark MediaPipe và một clip vẽ COCO-17 quy đổi. Tên file chứa session, instance, nhãn action và rep. Nếu muốn cập nhật video đã tồn tại, thêm `--overwrite`.

Chỉ các khớp có confidence/visibility từ ngưỡng `0.3` trở lên mới được nối/vẽ; đổi ngưỡng bằng `--confidence-threshold` (0–1). Nếu clip preview không bao phủ trọn action, script báo thiếu frame; hãy trích pose đầy đủ trước khi visualization.

## 9. Thu session/subject tiếp theo

Chỉ chuyển tiếp sau khi QC session hiện tại xong. Chạy lại đúng lệnh ở mục 5, đổi `--session` (1–4) hoặc `--subject` (1–20), giữ nguyên camera/thiết lập/plan cho toàn bộ dataset. Session 1–2 là movement; session 3–4 là gesture.

Collector không ghi đè video/IMU đã tồn tại. Nếu cần thu lại, giữ nguyên bản lỗi để đối chiếu và dùng output folder mới có tên rõ ràng; chỉ đưa session đạt QC vào dataset chính thức.

## Ghi chú PowerShell

- Dấu backtick `` ` `` cuối dòng là ký tự nối dòng PowerShell; không được có khoảng trắng phía sau.
- `--cam-index` chỉ dành cho camera USB/OpenCV. `--camera-url` hoặc `CAMERA_RTSP_URL` dành cho RTSP; chỉ dùng một nguồn camera mỗi lần chạy.
- Biến môi trường RTSP tồn tại trong phiên PowerShell đã đặt nó; không đưa thông tin xác thực vào file hoặc ảnh chụp.
