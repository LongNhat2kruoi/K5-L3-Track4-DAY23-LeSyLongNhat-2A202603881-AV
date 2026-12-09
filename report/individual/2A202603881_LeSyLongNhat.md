# Day 23 · Báo cáo · nhánh AV

- Họ tên: Lê Sỹ Long Nhật
- MSSV: `2A202603881`
- Nhánh chính: AV
- Môi trường chạy: `python 3.14.10 · numpy 2.4.6 · Windows AMD64`
- Dùng AI thế nào (nếu có): Có sử dụng trợ lý AI để rà soát cấu trúc repo, đối chiếu công thức bộ lọc Kalman / Mahalanobis / Hungarian / ByteTrack / ORU và kiểm tra tính nhất quán số liệu giữa `results.json`, `results/*.csv` và báo cáo; toàn bộ mã nguồn `solution.py`, kịch bản thí nghiệm và số liệu đều được chạy kiểm chứng trực tiếp bằng `pytest` và `verify.py --rerun`.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `24 passed in 1.29s` (22 test bắt buộc TODO 1–7 + 2 test bonus ORU).

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): `TODO 4 (associate)` dễ nhầm nhất ở bước xử lý ngưỡng `max_cost` trước hay sau khi gọi `linear_sum_assignment`. Nếu gọi Hungarian trên ma trận gốc rồi mới lọc các cặp có `cost > max_cost`, thuật toán có thể ghép một cặp vượt ngưỡng (như ô `0.51` trong ma trận `[[0.49, 0.51], [0.0, 0.49]]` với `max_cost = 0.5`) rồi loại bỏ sau, làm mất cặp hợp lệ còn lại; thay mọi ô `> max_cost` bằng `INF_COST` *trước* khi giải mới bảo đảm tối đa số cặp hợp lệ rồi mới tối thiểu tổng chi phí.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):
> Tôi đoán HOTA trên tuning (normal) sẽ cao nhất ở sigma_a lớn hơn mặc định (khoảng 2–4 m/s^2) và r_scale lớn hơn 1 (khoảng 2) vì xe máy lượn lách và nhiễu LiDAR thực tế lớn hơn mô hình danh định nên mặc định (1, 1) sẽ overconfident (NIS >> 2), làm gate chi-square 9.21 loại nhầm phép đo đúng.

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | `σa 1 · σR×1` (`sigma_a=1.0, r_scale=1.0`) | 0.4849 | 0.4078 | 2.6635 |
| chọn | `σa 8 · σR×3` (`sigma_a=8.0, r_scale=3.0`) | 0.6457 | 0.5676 | 0.4733 |

- **NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 2 (số chiều phép đo):** Cấu hình chọn có `NIS_mean = 0.4733` trên eval (`0.428` trên tuning), nhỏ hơn nhiều so với `0.8 × 2 = 1.6` nên kết luận `underconfident` (bộ lọc khai báo độ bất định `Q`, `R` lớn hơn mức sai lệch thực tế). Ngược lại, cấu hình mặc định có `NIS_mean = 2.6635` trên eval (`2.6238` trên tuning), lớn hơn `1.2 × 2 = 2.4` nên `overconfident`. Trong tracker, chỉ các cặp *đã qua gate `χ² = 9.21` và được ghép* mới ghi nhận NIS, nên bản thân gate cắt bỏ đuôi lớn của phân phối χ² (kéo NIS trung bình xuống còn khoảng ~1.9 ngay cả khi bộ lọc nhất quán), còn các lần ghép nhầm lại đẩy NIS lên cao.
- **So hai ô của lưới A có cùng tỉ lệ `q / r` (hoặc `σa / σR`):** Xét hai ô cùng tỉ lệ `σa / r_scale = 2` trên tuning:
  - `σa 2 · σR×1`: HOTA `0.5153`, IDSW `28.75`, RMSE_pos `0.2372` m, NIS_mean `2.6093`.
  - `σa 4 · σR×2`: HOTA `0.6413`, IDSW `9.0`, RMSE_pos `0.244` m, NIS_mean `0.911`.
  - **Giải thích:** Kalman gain `K` chỉ phụ thuộc vào tỉ số giữa `Q` và `R`, nên khi nhân cả `σa` và `r_scale` lên `k = 2` lần, quỹ đạo ước lượng và sai số vị trí `RMSE_pos` đổi rất ít (`0.2372` vs `0.244` m). Tuy nhiên `Q` và `R` đều tăng gấp `k² = 4` lần, làm hiệp phương sai đổi mới `S = H P H^T + R` tăng gấp `~4` lần: hệ quả là `NIS = y^T S^-1 y` giảm mạnh theo tỉ lệ `~1/k²` (`2.6093 → 0.911`, giảm thêm do ít ghép nhầm), đồng thời với cùng ngưỡng gate `χ² = 9.21`, bán kính gate trong không gian mét tăng khoảng `k = 2` lần nên giữ được phép đo của xe máy lượn lách, giảm IDSW từ `28.75` xuống `9.0` và kéo HOTA tăng vọt từ `0.5153` lên `0.6413`.
- **Dự đoán đúng hay sai, ở điểm nào, và vì sao?** Đúng ở cơ chế và hướng điều chỉnh: mặc định `(1, 1)` quả thực `overconfident` (`NIS_mean = 2.6238` tuning, `2.6635` eval) và cần tăng cả `sigma_a` lẫn `r_scale`. Tuy nhiên, dự đoán chưa chính xác ở mức giá trị tối ưu: cấu hình đạt HOTA cao nhất trên tuning là `σa 8 · σR×3` (mức cao nhất trên lưới, chấp nhận NIS `0.428` `underconfident`) chứ không dừng ở vùng `σa 2–4, r_scale 2`, vì trong mô phỏng này ngưỡng gate cố định `9.21` khiến việc mở rộng độ bất định (nới gate thực tế) cứu được nhiều phép đo đổi hướng đột ngột hơn là việc giữ NIS sát `2`.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):
> Tôi đoán trên eval (cả normal và dense), bước tăng HOTA nhiều nhất là thêm ByteTrack 2 tầng vì các xe bị xe buýt che một phần hoặc ở xa chỉ cho detection điểm thấp (0.1–0.5), tầng 2 giữ được track thay vì mất ID; còn Hungarian chỉ hơn greedy rất ít vì sau gate Mahalanobis mỗi track chỉ còn 1–2 ứng viên gần.

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| `Euclid 2 m · greedy · 1 tầng` | 0.5400 | 0.6035 | 6.75 | 0.4746 |
| `Mahalanobis · greedy · 1 tầng` | 0.5340 | 0.6078 | 10.75 | 0.4778 |
| `Mahalanobis · Hungarian · 1 tầng` | 0.5442 | 0.6076 | 9.75 | 0.4738 |
| `+ ByteTrack 2 tầng` | 0.5676 | 0.6515 | 9.00 | 0.5170 |
| `Euclid 2 m · Hungarian · 2 tầng` | 0.5681 | 0.6339 | 5.50 | 0.5106 |

- **Bậc tăng HOTA nhiều nhất và cơ chế:** Bước `+ ByteTrack 2 tầng` tăng HOTA nhiều nhất trên cả `normal` (`0.5442 → 0.5676`, `+0.0234`) và `dense` (`0.4738 → 0.5170`, `+0.0432`). Cơ chế: sau khi ghép tầng 1 với detection điểm cao (`score >= 0.5`), các track đã confirmed còn lại được ghép tiếp ở tầng 2 với detection điểm thấp (`0.1 <= score < 0.5`) trong gate chặt hơn (`5.99`), giúp giữ track của các xe bị xe buýt che một phần hoặc ở xa (`DetRe` eval normal tăng từ `0.4896` lên `0.5324`; eval dense tăng từ `0.4143` lên `0.4752`), kéo cả `DetA` lẫn `IDF1` tăng mạnh (`0.6076 → 0.6515` trên normal; `0.5233 → 0.5861` trên dense).
- **Hungarian so với greedy: chênh bao nhiêu, và vì sao chỉ chừng đó:** Trên tuning normal, `Mahalanobis · Hungarian · 1 tầng` đạt `0.6170` HOTA so với `0.6157` của `Mahalanobis · greedy · 1 tầng` (`+0.0013`). Trên eval normal, chênh lệch là `+0.0102` (`0.5442` vs `0.5340`, `IDSW` `9.75` vs `10.75`); trên eval dense là `-0.0040` (`0.4738` vs `0.4778`). Chênh lệch nhỏ là do sau bước gate (`χ² = 9.21`), phần lớn đối tượng trên đường giữ khoảng cách theo luật bám xe, nên mỗi hàng của ma trận cost thường chỉ có 0 hoặc 1 ứng viên hợp lệ; Hungarian chỉ khác greedy trong số ít khung có 2 xe máy sát nhau tạo xung đột ghép cặp.
- **`dense` có đổi kết luận không:** Không đổi kết luận chính: `+ ByteTrack 2 tầng` vẫn là bước nhảy lớn nhất (`+0.0432` HOTA trên eval dense) và đạt HOTA cao nhất (`0.5170`, vượt `Euclid 2 m · Hungarian · 2 tầng` `0.5106`), trong khi trên eval normal hai cấu hình 2 tầng gần như ngang nhau (`0.5676` vs `0.5681`). Điểm khác biệt ở `dense` là do `σa=8, r_scale=3` làm elip gate Mahalanobis rộng hơn `2 m`, nên ở tầng 1 nó sinh nhiều `IDSW` (`12.75–13.25`) hơn Euclid (`11.5`), khiến `Euclid 2 m · Hungarian · 2 tầng` có `IDSW` thấp hơn (`8.75` vs `13.25`) dù `HOTA` thấp hơn vì bỏ sót detection xa (`DetRe 0.4564` vs `0.4752`).

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):
> Tôi đoán trên tuning (normal), n_init=3 giữ cân bằng tốt để lọc bóng ma/biển báo (giảm FP so với n_init=1) còn max_age lớn hơn mặc định (khoảng 40 bước = 4s) sẽ tăng HOTA và giảm IDSW vì xe bị xe buýt dừng 7s che khuất có đủ thời gian giữ track chờ xuất hiện lại.

- **Cấu hình chọn, FP và IDSW so với mặc định (eval):**
  - Mặc định (`n_init 3 · max_age 10`): HOTA `0.5676`, `FP = 3.0`, `IDSW = 9.0`, `IDF1 = 0.6515`, `DetRe = 0.5324` (eval, normal).
  - Cấu hình chọn (`n_init 1 · max_age 10`): HOTA `0.5967` (`+0.0291`), `FP = 30.5` (`+27.5`), `IDSW = 13.5` (`+4.5`), `IDF1 = 0.6882`, `DetRe = 0.5729` (eval, normal).
- **Đánh đổi bạn thấy:**
  - `n_init` nhỏ (`1` thay vì `3`): xác nhận track ngay từ khung đầu tiên có detection điểm cao nên không bỏ lỡ 2 khung khởi đầu của mọi xe mới hoặc track vừa tạo lại, làm `TP` eval tăng (`1661.75 → 1768.0`) và HOTA tăng lên `0.5967`; nhưng đánh đổi bằng việc không lọc được detection "bóng ma" thoáng qua khiến `FP` tăng gấp 10 lần (`3.0 → 30.5`) và `IDSW` tăng (`9.0 → 13.5`).
  - `max_age` dài (`40` bước = 4 s thay vì `10` = 1 s): dự đoán ban đầu đã **sai** ở điểm này. Khi không có phép đo trong thời gian dài, `kf_predict` với `σa = 8.0` làm `P` phình rất nhanh, elip gate nở rộng và track trôi theo vận tốc cũ đi ghép nhầm vào các xe khác hoặc bóng ma. Vì vậy trên tuning, tăng `max_age` từ `10` lên `40` làm `FP` tăng vọt (`19.0 → 67.0` ở `n_init=1`, `1.5 → 44.0` ở `n_init=3`), `IDSW` tăng mạnh (`13.75 → 38.25` và `4.75 → 32.5`), kéo HOTA giảm (`0.6548 → 0.6341` và `0.6457 → 0.6193`). Ngược lại `max_age = 3` (0.3 s) quá ngắn, làm HOTA tụt xuống `0.5934` (`n_init=1`) / `0.5778` (`n_init=3`).

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (cấu hình chọn ở C `n_init=1, max_age=10`, 4 seed tuning, mật độ `normal`, từ `results/diagnose_tuning.csv`):

| seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `897913` | 19 | 8 | 7 | 4 | 19 | 0 | 3 | 0 | 504 |
| `306014` | 7 | 1 | 4 | 2 | 5 | 2 | 0 | 0 | 298 |
| `388426` | 4 | 0 | 4 | 0 | 3 | 1 | 0 | 0 | 387 |
| `440937` | 30 | 22 | 6 | 2 | 28 | 2 | 25 | 1 | 407 |
| **Tổng (4 seed)** | **60** | **31** | **21** | **8** | **55** | **5** | **28** | **1** | **1596** |

- **Loại đổi ID nhiều nhất và giải thích:** Nhóm khoảng mất dấu nhiều nhất là **`swap_0gap` (31/60 lần, chiếm 51.7%)**, theo sau là `gap_2_10` (21/60, 35.0%) và `gap_11plus` (8/60, 13.3%). Về đối tượng, `bike` chiếm tới **55/60 lần (91.7%)**, và cờ ngữ cảnh đi kèm nhiều nhất là **`pair_bikes` (28/60 lần, 46.7%)** — riêng seed `440937` có 25/30 lần là `pair_bikes` và 22/30 là `swap_0gap`. Cơ chế: hai xe máy chạy song song gần nhau (cách hơn 1 m) rồi lách chuyển làn; vì `σa=8, r_scale=3` giữ hiệp phương sai lớn nên hai phép đo nằm lọt vào gate của cả hai track, dẫn tới hoán đổi ID qua lại liên tiếp (`gap_steps = 1`). Ngoài ra khi `gap_steps > 10` (vượt `max_age = 10`), track cũ đã bị xoá nên khi vật xuất hiện lại buộc phải cấp ID mới.
- **Một ví dụ cụ thể xem trong trình xem:** Từ `results/diagnose_tuning_events.csv`, mở bằng `python run_lab.py view --mssv 2A202603881 --index 0` (`results/view_tuning0_normal.html`, seed `897913`):
  - Tại `t = 9.0 s`, `actor = 12` (`bike`) đổi `old_id = 9 → new_id = 11` (`gap_steps = 1`) đồng thời `actor = 16` (`bike`) đổi `old_id = 11 → new_id = 16` (`gap_steps = 2`), rồi ngay tại `t = 9.1 s` hai track lại đổi ngược về `11 → 9` (`actor 12`) và `16 → 11` (`actor 16`) — điển hình cho lỗi `swap_0gap` khi hai xe máy áp sát nhau.
  - Cũng trên seed `897913` tại `t = 10.1 s`, `actor = 17` (`bike`, `pair_bike=True`) đổi `old_id = 7 → new_id = 14` với `gap_steps = 60` (6.0 s, vượt `max_age = 10`).
- **Tracker cần thêm thông tin gì để sửa lỗi này:** Tracker hiện chỉ dựa vào tâm 2D `[px, py]` và mô hình vận tốc không đổi (CV). Để giải quyết hai lỗi trên, tracker cần: (1) **đặc trưng phân biệt cá thể** (kích thước hộp bao 3D từ cụm điểm LiDAR, hình dáng/màu sắc re-ID từ camera) để không tráo ID hai xe máy song song; và (2) **mô hình động học có gia tốc/góc lái (CTRV/IMM)** hoặc **bộ nhớ re-ID dài hạn** để nối lại đúng ID sau khi bị che khuất vượt `max_age`.

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (chép `predictions.D.text`):
  > Giả thuyết: bật oru=True (OC-SORT observation-centric re-update) sẽ giảm IDSW và cải thiện HOTA trên eval (cả normal và dense) so với C-chosen vì sau các quãng bị che nhiều bước (gap >= 2), việc nội suy phép đo ảo giúp ước lượng lại vận tốc chính xác hơn so với chỉ predict thẳng, tránh lệch gate ở các khung kế tiếp.
- **Các lần thử trên tuning và vì sao chọn nhãn đã `--final`:** Đã thử một thay đổi chính duy nhất là nhãn `oru-on` (`configs/D-oru.json`, `{"oru": true}`). Trên tuning `normal`, `oru-on` cải thiện nhẹ HOTA (`0.6548 → 0.6570`), AssA (`0.6638 → 0.6706`) và giảm mạnh IDSW (`13.75 → 8.75`); trên tuning `dense`, HOTA giảm nhẹ (`0.6216 → 0.6181`) dù IDSW giảm (`13.75 → 12.75`). Giữ nguyên nhãn `oru-on` để chạy `D --final` một lần trên eval nhằm kiểm chứng tác động thực tế của ORU trên cả hai mật độ.
- **Thay đổi** (nội dung `src/av/configs/D-oru.json`):
```json
{
  "oru": true
}
```

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| `C-chosen` | 0.6548 | 0.6216 | 0.5967 | 0.5410 | 13.50 |
| `oru-on` (`--final`) | 0.6570 | 0.6181 | 0.6019 | 0.5292 | 13.00 |

*(Các chỉ số eval dense khác từ `results.json`: `C-chosen` đạt `IDF1 0.6311`, `IDSW 20.00`, `AssA 0.5797`; `oru-on` đạt `IDF1 0.6220`, `IDSW 22.25`, `AssA 0.5569`.)*

- **Kết luận và cơ chế:** Giả thuyết chỉ đúng một phần trên `normal` (HOTA eval tăng `+0.0052`: `0.5967 → 0.6019`, IDF1 tăng `0.6882 → 0.6979`, IDSW giảm `13.5 → 13.0`), nhưng **không cải thiện trên `dense`** (HOTA eval giảm `-0.0118`: `0.5410 → 0.5292`, IDSW eval tăng `20.00 → 22.25`). Cơ chế: với `max_age = 10` (1.0 s), các quãng che khuất dài sau xe buýt (như 8 sự kiện `gap_11plus` từ 34–240 bước trong `diagnose_tuning_events.csv`) đều đã xoá track trước khi vật tái xuất hiện nên ORU không chạy. Với các quãng ngắn `2 <= gap <= 10` bước (21/60 sự kiện trong `diagnose_tuning_events.csv`), ORU nội suy tuyến tính `z_last → z_new` và cập nhật lại nhiều lần giúp ổn định vận tốc trong cảnh `normal`; nhưng trong cảnh `dense` có nhiều xe máy chuyển làn cong sát nhau, việc nội suy theo đoạn thẳng và thu nhỏ `P` qua `gap` bước update ảo làm tăng nhẹ `NIS_mean` (`0.5095 → 0.5270` eval dense) và kéo lệch dự đoán vận tốc tức thời, khiến track dễ ghép sai hoặc đứt quãng sau đó.

## 7. Metric

Một chỗ trong số liệu cho thấy **MOTA** và **IDF1 / HOTA** kể hai câu chuyện hoàn toàn khác nhau nằm ở **Thí nghiệm C (tuning)** khi so sánh hai cấu hình **`n_init 1 · max_age 3`** và **`n_init 5 · max_age 10`**:

| cấu hình (C, tuning, normal) | MOTA | TP | FN | FP | IDSW | IDF1 | HOTA | AssA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `n_init 1 · max_age 3` | **0.6491** | 1857.50 | 984.50 | 13.25 | 14.50 | **0.6469** | **0.5934** | 0.5698 |
| `n_init 5 · max_age 10` | **0.6033** | 1705.00 | 1137.00 | 0.75 | 4.50 | **0.7130** | **0.6150** | 0.6574 |

`n_init 1 · max_age 3` có **MOTA cao hơn hẳn** (`0.6491` so với `0.6033`, hơn `+0.0458`) nhưng **IDF1 lại thấp hơn hẳn** (`0.6469` so với `0.7130`, kém `-0.0661`) và **HOTA cũng thấp hơn** (`0.5934` so với `0.6150`, kém `-0.0216`). Nguyên nhân:
- **MOTA** (`1 - (FN + FP + IDSW) / GT`) coi mỗi lỗi `FN`, `FP` và `IDSW` có trọng số ngang nhau (`1` đơn vị trên `GT = 2842`). Vì `n_init=1` không trễ 4 khung đầu nên thu thêm `152.5` `TP` (giảm `152.5` `FN`), hoàn toàn lấn át việc `IDSW` tăng thêm `10` lần (`10 / 2842 ≈ 0.0035`) và `FP` tăng `12.5`.
- Ngược lại, **IDF1** và thành phần **AssA** của **HOTA** đo độ nhất quán toàn cục của từng quỹ đạo ID: mỗi lần track bị đứt sau 0.3 s (`max_age=3`) và tạo ID mới (`IDSW=14.5`, tổng `n_tracks=24.25` so với `13.25`) sẽ chặt quỹ đạo thành nhiều mảnh (`IDFP = 358.25` vs `90.5`), kéo `AssA` tụt từ `0.6574` xuống `0.5698` và làm `IDF1` lẫn `HOTA` giảm mạnh.

## 8. Bonus · ORU (`oru_reupdate`)

- **Kiểm thử đơn vị:** Cả hai test bonus (`test_bonus_oru_follows_virtual_trajectory` và `test_bonus_oru_fixed_values`) đều đạt khi chạy `python -m pytest -q tests`.
- **Kết quả đo khi bật `oru=True` trong thí nghiệm D (`configs/D-oru.json`, cấu hình nền `C-chosen`: `sigma_a=8.0, r_scale=3.0, n_init=1, max_age=10`):**
  - Tuning `normal`: HOTA `0.6548 → 0.6570` (`+0.0022`), IDF1 `0.7620 → 0.7634`, IDSW `13.75 → 8.75`.
  - Tuning `dense`: HOTA `0.6216 → 0.6181` (`-0.0035`), IDF1 `0.7348 → 0.7279`, IDSW `13.75 → 12.75`.
  - Eval `normal`: HOTA `0.5967 → 0.6019` (`+0.0052`), IDF1 `0.6882 → 0.6979`, IDSW `13.50 → 13.00`.
  - Eval `dense`: HOTA `0.5410 → 0.5292` (`-0.0118`), IDF1 `0.6311 → 0.6220`, IDSW `20.00 → 22.25`.
- **Giải thích theo độ dài quãng bị che thực tế:** Trong kịch bản giờ cao điểm với `C-chosen` (`max_age = 10` bước = 1.0 s), phân bố các sự kiện đổi ID trong `results/diagnose_tuning_events.csv` (60 sự kiện) gồm `31` sự kiện `gap <= 1` (ORU không chạy vì điều kiện `gap >= 2`), `21` sự kiện `2 <= gap <= 10` (chỉ có 21 sự kiện có cơ hội nằm trong cửa sổ sống của track trước khi bị xoá), và `8` sự kiện `gap_11plus` kéo dài từ `34` tới `240` bước (3.4–24.0 s, ví dụ các quãng bị xe buýt dừng 7 s che khuất). Vì track bị xoá sau 10 bước mất dấu, ORU **không thể cứu các quãng che khuất dài** vốn là động lực thiết kế chính của OC-SORT. Trên các quãng ngắn 2–10 bước, ORU giúp giảm nhẹ IDSW ở `normal`, nhưng ở `dense` (xe máy lượn cong sát nhau) việc nội suy tuyến tính và cập nhật lại `gap` bước làm `P` co lại và lệch hướng tức thời của xe máy, dẫn tới giảm HOTA eval `dense`.
