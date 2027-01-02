# DENICE V6 · 100 client trên Kaggle

## V6.3 · Đối chiếu trực tiếp với V6.2

Import [DENICE_V63_100_EVAL_KAGGLE.ipynb](DENICE_V63_100_EVAL_KAGGLE.ipynb), gắn dataset 100 client và hai output train V5 gốc và resume. Bật GPU và Internet. Chỉ dùng checkpoint tin cậy. Giữ `INPUT_VERSION="v5"`, `RECOVER_V5=True`, `POLICY="specialist_guard"`. Chạy tất cả các ô. Thư mục kết quả là `denice_v63_eval_v5_specialist_guard`. Không cần output eval V6.2.

- Mặc định chỉ chạy mốc sau hợp nhất T5. Log train 120 round và số checkpoint đã đo trên TEST là hai chỉ số riêng. Để tính BWT và forgetting theo task, chọn `TASKS=list(range(6))`, `ROUNDS=[]`, `INCLUDE_BOUNDARIES=True`. Muốn thêm từng round, đặt `ROUNDS=list(range(20))`. Gắn output V6.3 của phiên trước và đặt `PREVIOUS` trỏ đến thư mục chứa training_cost.json để bỏ qua các mốc đã hoàn tất. Giữ nguyên hai input train và dataset.
- Đối chứng V6.2 dùng cùng checkpoint, shard TEST và expert. Hai nhánh đều sử dụng lại TRAIN của các lớp đã thấy. Đây là đánh giá sau huấn luyện, cần công bố rõ quyền truy cập lại dữ liệu và chi phí bổ sung. Các kết quả TEST trước đã được tham khảo khi thiết kế. Nên kiểm định cuối trên tập độc lập chưa dùng để phát triển.
- V6.3 dựng thêm 32 cây Extra Trees từ cùng trung bình nhóm đã dùng trong V6.2. Mỗi client tính histogram ở các lá từ phần TRAIN dùng để fit, với trọng số theo số mẫu của cặp client và lớp. Các histogram được cộng trước khi tính xác suất cho T2, T5 và BENIGN. Phần hiệu chỉnh TRAIN tách khỏi phần fit router, nhưng có thể từng được backbone học. Mô phỏng chạy trong một tiến trình. Việc trao đổi tóm tắt không bảo đảm riêng tư vi sai.
- Chọn ngưỡng tối đa hoá F1 có trọng số trên lưới cố định. Cần ít nhất 30 đề xuất và 15 trường hợp đúng. Precision có trọng số phải đạt 55% với T2 và T5, 65% với BENIGN. Với BENIGN, tỷ lệ tấn công bị đề xuất là BENIGN tối đa 0,15% trên phần hiệu chỉnh có trọng số. Tỷ lệ này không giới hạn FNR thực tế trên TEST. Ngưỡng null tắt đề xuất tương ứng.
- Xét chuyển T1/T3 về T2 và T0/T4 về T5. Giữ các mẫu đã được V6.2 nhận diện BENIGN hoặc chọn T5. Khôi phục T5 của V6.1 khi tuyến thay thế T0/T4 thiếu chắc chắn và có đủ bằng chứng bổ trợ. Khi không hiệu chỉnh được ngưỡng T5, chỉ khôi phục nếu cả hai phiếu task và lớp đều yếu. Expert Fusion chạy lại trong phạm vi tuyến thay đổi. Đề xuất BENIGN đủ mạnh được áp dụng sau expert.
- Xem `task_metrics.csv` và `client_task_metrics.csv` với cột đối chứng `v62_*`. Lọc `client_id=ALL` trong `v62_vs_v63_by_task.csv` và `v62_vs_v63_routes.csv` để xem điểm từng task và các hướng nhầm. Kiểm tra đồng thời Macro F1, binary_fpr, attack_recall, T2 và T5. Trong `per_class_metrics.csv`, đối chiếu các lớp 12–17, 30–33 và BENIGN (ID 1).
- `router_calibration.json` ghi ngưỡng và số đếm theo thứ tự T2, T5, BENIGN. Mỗi mức ghi số đề xuất, số đúng và hai số tương ứng sau khi gán trọng số. `router_cost_by_task.csv` so sánh `v62_payload_bytes` với `estimated_payload_bytes` của V6.3. Giữ nguyên số trung bình để tái hiện V6.2, nén không mất dữ liệu bằng zlib và tính cả histogram, bảng xác suất cùng số liệu hiệu chỉnh. Đây là số byte ước tính cho một lần trao đổi của router, tách khỏi log train, chưa gồm giao thức và truyền nhiều chặng. `specialist_s` nằm trong `fit_wall_s`, `histogram_s` nằm trong `specialist_s`. Thời gian eval bao gồm cả đối chứng.

## V6.2 · So sánh với V6.1 trên cùng checkpoint

Import [DENICE_V62_100_EVAL_KAGGLE.ipynb](DENICE_V62_100_EVAL_KAGGLE.ipynb) vào Kaggle, giữ dataset 100 client và hai output train V5 như lần chạy V6.1. Bật GPU và Internet. Với preset này, giữ `INPUT_VERSION="v5"`, `RECOVER_V5=True`, `POLICY="hybrid_guard"`. Thư mục kết quả là `denice_v62_eval_v5_hybrid_guard`. Chỉ nạp checkpoint tin cậy.

| Phạm vi | TASKS | ROUNDS | INCLUDE_BOUNDARIES |
|---|---|---|---|
| Thử nhanh cuối T5 (mặc định) | `[5]` | `[]` | `True` |
| Sáu mốc để đánh giá BWT và forgetting | `list(range(6))` | `[]` | `True` |
| 120 round và sáu mốc sau hợp nhất | `list(range(6))` | `list(range(20))` | `True` |

Nếu phải chia nhiều phiên, gắn output eval V6.2 trước đó, đặt `PREVIOUS` trỏ đến thư mục chứa training_cost.json của cùng phiên bản, giữ nguyên các input train và dataset. Đặt phạm vi cần hoàn thành. Các báo cáo hợp lệ được chép sang output và bỏ qua khi suy luận. Kiểm tra coverage.csv trước khi kết luận đã đủ tất cả mốc.

### Phương pháp và giới hạn

- Tại mỗi task, đọc lại TRAIN thuộc client và lớp đã thấy. Giữ nguyên cách chia mẫu của V6.1. Tối đa 200 mẫu cho mỗi cặp client và lớp, tách 1/5 để hiệu chỉnh. Backbone hoặc expert có thể từng học phần này. Đây là đánh giá sau train có truy cập lại dữ liệu lịch sử. Cần ghi rõ điều kiện này khi so sánh với phương pháp học liên tục cấm đọc lại dữ liệu.
- V6.1 dùng tối đa 4 trung bình mỗi cặp. V6.2 bổ sung tối đa 32 trung bình từ cùng phần fit, mỗi nhóm có ít nhất 4 mẫu. Mô hình Extra Trees gồm 64 cây học từ các trung bình này. Không xuất mẫu hay mô hình vào các CSV. Việc chia sẻ trung bình không cung cấp bảo đảm riêng tư vi sai.
- Mỗi ngưỡng được chọn từ lưới cố định trên phần TRAIN hiệu chỉnh. Trong router_calibration.json, forest_counts chứa các task trước, rồi từng lớp. Bốn cột lần lượt là số được chọn, số đúng, số được chọn và số đúng sau khi gán trọng số theo số mẫu TRAIN của cặp client và lớp. Yêu cầu cho task là ít nhất 40 mẫu, precision 75% và precision có trọng số 82%. Với lớp là 25 mẫu, 80% và 90%. Riêng BENIGN, số tấn công bị đề xuất thành BENIGN có trọng số phải ở mức tối đa 0,2% số tấn công hiệu chỉnh. Đây là tiêu chí chọn ngưỡng, không đảm bảo tỷ lệ bỏ sót trên TEST.
- V6.1 là mốc đối chứng và phương án dự phòng. Khi detector ủng hộ tuyến V6.1 với chênh lệch hai điểm cao nhất từ 0,50, phiếu task mới phải đạt ít nhất 0,85 hoặc có đề xuất lớp đủ mạnh cùng task. Để đổi một dự đoán BENIGN sang tấn công cần đề xuất lớp đạt cả ngưỡng riêng và 0,95. Nhánh V6.2 chạy lại adapter và Expert Fusion cho các tuyến thay đổi. Sau đó mới áp dụng đề xuất lớp đủ mạnh trong task đã chọn. Ngưỡng null tắt riêng đề xuất tương ứng.
- Trong v61_vs_v62_by_task.csv, lọc client_id=ALL để đọc kết quả gộp. So sánh cả T2, T5, Macro F1, binary_fpr và attack_recall. Các cột v61_* trong task_metrics.csv là đối chứng. Đọc native_accuracy, post_expert_accuracy rồi accuracy để phân biệt ảnh hưởng của Expert và bước hiệu chỉnh lớp.
- Chi phí train và chi phí router được báo cáo riêng. Phần byte của router ước tính gửi trung bình và số đếm rồi nhận bộ trung bình và ngưỡng chung một lần mỗi task. Thời gian fit rừng cây đo một lần trong mô phỏng. Chưa tính nhân bản huấn luyện rừng ở 100 client, giao thức mạng hoặc nhiều chặng. Thời gian eval gồm cả nhánh đối chứng. Không cộng thời gian hoặc byte của các lần chạy lại như các round train mới.

Chạy `python -m pytest denice_v6 -q` để kiểm tra cả ba phiên bản.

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
