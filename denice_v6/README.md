# DENICE V6 · 100 client trên Kaggle

## V6.1 · Đánh giá checkpoint có sẵn

[DENICE_V61_100_EVAL_KAGGLE.ipynb](DENICE_V61_100_EVAL_KAGGLE.ipynb) đã chọn sẵn hai output V5 bị ngắt và resume, dataset 100 client, T5 sau hợp nhất. Bật Internet, GPU và chạy tất cả các ô. Giữ nguyên ba input như phiên bản Kaggle chạy Oracle. Thư mục mặc định là `denice_v61_eval_v5_proto_guard`. Với đầu vào V6 cũ, đặt `INPUT_VERSION="v6"` và `RECOVER_V5=False`.

| Policy riêng của V6.1 | Cách chọn task | Dữ liệu bổ sung |
|---|---|---|
| `proto_guard` | Giữ tuyến V5 khi prototype thiếu bằng chứng. Nếu có đủ bằng chứng, dùng task của prototype gần nhất | Các file TRAIN thuộc những client và lớp đã thấy |
| `strict_hard` | Chọn một task bằng detector gốc và giới hạn nhãn theo task | Không cần tạo prototype |
| `oracle_strict` | Dùng task thật để chẩn đoán. Kiểm tra số lỗi chéo task bằng 0 | Task thật từ nhãn TEST |

Khi thiếu hồ sơ task, V6.1 chỉ cho phép các nhãn của task được chọn, kể cả bốn nhãn cuối T5. Với `proto_guard`, nếu task đó trùng với task đề xuất, nhãn gần nhất thay cho đầu ra native thiếu hồ sơ. Không tạo thêm adapter hoặc giả định client từng học task đó. Expert chỉ được đổi nhãn trong một task với ngưỡng V5. Chỉ số native trong chế độ này bao gồm cả dự đoán thay thế trước bước expert.

### Quy trình đánh giá

- V6.1 giữ nguyên trọng số và chi phí train gốc. `proto_guard` là thí nghiệm hậu huấn luyện có truy cập lại TRAIN. Không so sánh như một phương pháp chỉ dùng checkpoint. Để đo phần thay đổi của router, so sánh với `strict_hard` trên cùng mốc, cùng client và cùng cách chia TEST.
- Mỗi client lấy tối đa 200 hàng cho mỗi lớp có ít nhất 5 mẫu, tách khoảng 20% để hiệu chỉnh router. Từ phần còn lại tạo tối đa 4 tâm mỗi lớp mỗi client trong không gian 39 đặc trưng sau biến đổi asinh. Mô phỏng chia sẻ các tâm có nhãn trong bộ nhớ. Không xuất mẫu TRAIN hoặc tâm ra báo cáo. Đây là mô phỏng trao đổi bổ sung ngoài giao thức train ban đầu.
- Độ tin cậy dựa trên chênh lệch tương đối giữa khoảng cách tới tâm gần nhất và tâm gần nhất của task khác. Chọn ngưỡng thấp nhất trên lưới có ít nhất 50 mẫu hiệu chỉnh và độ chính xác chọn task tối thiểu 85% cho task đề xuất. Nếu không đạt, giữ tuyến gốc. Dữ liệu hiệu chỉnh tách khỏi phần tạo tâm, nhưng có thể đã được mô hình gốc dùng trong train. Không dùng nhãn TEST để chọn ngưỡng.
- Trong `task_metrics.csv`, so sánh `base_route_accuracy` với `route_accuracy`, `route_rescued` với `route_broken` và `native_accuracy` với `accuracy`. Kiểm tra thêm `macro_f1`, `binary_fpr`, `attack_recall` và `missing_true_profile`. Xem `router_calibration.json` cùng hai CSV `router_cost_*` để biết thời gian và tải ước tính riêng cho bước trao đổi, không cộng lặp mỗi round. Chạy riêng từng policy, giữ output riêng.
- `0/120 round` và `1/6 mốc sau hợp nhất` là kết quả đúng cho cấu hình mặc định. Chọn `TASKS=list(range(6))` để đo forgetting và BWT sau từng task. Thêm `ROUNDS=list(range(20))` để chạy cả 120 round. Khi dùng PREVIOUS, giữ nguyên TRAIN, TEST và policy.
- Kiểm thử bằng `python -m pytest denice_v6/test_v6.py denice_v6/test_v61.py -q`. Notebook V6 cũ bên dưới vẫn ghim phiên bản ban đầu.

## Phiên bản V6 gốc

Nhánh này phát triển từ commit `70ab07d8` đã dùng cho V5. Hai notebook ghim cùng commit runtime và tự tải thư mục `candle_v4_runtime`. Bật Internet và GPU trên Kaggle. Các tên nội bộ `candle_v4` và `candle_v5_round_snapshots` được giữ để đọc đúng định dạng cũ.

## Thử trên checkpoint V5 hiện có

1. Import [notebook eval](DENICE_V6_100_EVAL_KAGGLE.ipynb), gắn dataset gốc và output train. Chỉ dùng checkpoint tin cậy do quá trình khôi phục dùng PyTorch pickle.
2. Đặt `INPUT_VERSION="v5"`. Khi gắn hai thư mục Kaggle của phiên bị ngắt và phiên khôi phục có `recovery_v5.json`, đặt `RECOVER_V5=True`. Với một output hoặc nhiều ZIP không trùng round, để False. Có thể dùng `DRIVE_ZIPS` cho các ZIP tải được. Notebook tìm cả thư mục lồng bên trong.
3. Đặt `TASKS=[5]`, `ROUNDS=[19]`, `INCLUDE_BOUNDARIES=True`. Chạy riêng từng policy. Dùng thư mục kết quả riêng và restart kernel khi đổi chế độ.

| POLICY | Ý nghĩa |
|---|---|
| pred_hard | Chọn một task và giới hạn nhãn, expert trong task đó như V5 |
| margin_top2 | Mở thêm task thứ hai khi điểm cosine chênh tối đa 0,05. Dùng adapter task thứ nhất và cho phép nhãn của hai task |
| pred_adapter_nomask | Giữ adapter dự đoán, cho phép toàn bộ nhãn đã học ở đầu ra native |
| oracle_hard | Chẩn đoán với task thật. Kết quả có cờ diagnostic_only và không đại diện cho triển khai |

Với margin_top2, expert task thứ hai phải có điểm tối thiểu 0,80. Nếu dự đoán native là BENIGN, expert chuyển sang tấn công cần ít nhất 0,90. Các ngưỡng cố định này là giả thuyết thực nghiệm. Không dùng TEST để chọn ngưỡng. Đối chiếu ánh xạ BENIGN = 1 trong bộ dữ liệu trước khi diễn giải FPR.

## Huấn luyện V6

1. Import [notebook train](DENICE_V6_100_TRAIN_KAGGLE.ipynb), gắn dataset 100 client. Có thể thử T0 bằng `TASK_START=0`, `TASK_END=0`, `RESUME_STATE=""`. Đặt TASK_END=5 để chạy cả 6 task nếu đủ tài nguyên. Mỗi task có 20 round R00–R19. Giới hạn dung lượng mặc định 20 GiB chỉ là ngưỡng kiểm tra của code, dung lượng máy thực tế có thể thấp hơn.
2. Giữ lại toàn bộ output của từng phiên, đặc biệt là `cost_by_round`, `round_inference_checkpoints`, `candle_v4_run_lock.json` và ZIP cuối task. Các ZIP inference được nén và lưu riêng từng round. ZIP cuối task chứa trạng thái sau hợp nhất và phần checkpoint cần cho continuation. Không thể thay thế 20 ZIP inference bằng một ZIP cuối task.
3. Tiếp tục giữa task bằng `continuation_state_latest.pt` cùng run lock. Đặt TASK_START bằng task đang chạy. Tiếp tục sau task N bằng `checkpoint_task_N_all_rounds.zip`, đặt TASK_START=N+1. Giữ nguyên đường dẫn dataset, output, replay và phiên bản runtime. Nếu phiên trước dừng khi đang ghi, chỉ giữ bản hợp lệ của mỗi round trùng. Notebook báo lỗi nếu hai bản khác nhau.
4. Mặc định lưu sketch nhị phân, lấy tối đa 48 mẫu train mỗi lớp cho router thay cho 20, cập nhật sau aggregation. `LOCAL_REPLAY=True` bật phát lại tại client và làm mới các task cũ khi có đủ dữ liệu. Chọn ngay khi bắt đầu. Tùy chọn này lưu tối đa 1.088 mẫu train trong bộ nhớ replay mỗi client, vì vậy phải giữ checkpoint resume riêng tư. Không gửi dữ liệu train lên GitHub.
5. Eval với `INPUT_VERSION="v6"`, `POLICY="margin_top2"`, `RECOVER_V5=False`. Gắn đầy đủ các output để tổng hợp 120 round và 6 mốc sau hợp nhất. Nếu hết giờ, gắn thêm output eval và trỏ `PREVIOUS` vào thư mục đã lưu của cùng phiên bản và policy. `COST_ONLY=True` tổng hợp chi phí mà không chạy suy luận.

## Kiểm tra kết quả

- Xem `coverage.csv` để phát hiện round thiếu checkpoint hoặc chi phí. So sánh `round` với `round` và `boundary` với `boundary`. Mốc boundary không phát sinh thêm round huấn luyện.
- Các bảng theo round, task, client, lớp và học liên tục giữ cách tính V5. `route_accuracy` đo top-1, `candidate_recall` đo độ phủ tập ứng viên, `final_task_accuracy` đo nhóm của nhãn cuối. Xem thêm `binary_fpr`, `attack_recall`, macro-F1, BWT, forgetting và các lỗi chéo task.
- Chi phí hệ thống và từng client dùng TX, RX, thời gian train, tổng hợp ngang hàng, cập nhật router và expert. Chỉ tính TX một lần cho toàn mạng. Không có server trung tâm riêng. Thời gian theo log không đo FLOPs hay điện năng. V6 cộng thêm thời gian cập nhật router sau aggregation nên cần tách cột này khi đối chiếu V5.
- Chạy `python -m pytest denice_v6/test_v6.py -q` từ gốc repo với môi trường có PyTorch, NumPy, scikit-learn và pytest. Kiểm thử tổng hợp xác minh logic, không xác nhận mức cải thiện trên TEST gốc.
