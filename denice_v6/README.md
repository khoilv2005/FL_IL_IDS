# DENICE V6 · 100 client trên Kaggle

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
