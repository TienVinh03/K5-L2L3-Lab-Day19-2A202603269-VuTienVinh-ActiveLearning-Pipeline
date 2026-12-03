# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO). Giữ cùng weight và cấu hình của đề giữa các vòng so sánh.
- **Số ảnh test và số box theo từng lớp**: 30 ảnh đã duyệt, 99 box: `car` 81, `truck` 7, `pedestrian` 11. Test được chốt ở commit `ccc620c3eca7abf666873657460fe32e6171d075`, trước baseline và train.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: dùng `al.py init --seed 42`, phân bố qua 7 đoạn ghi: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh và R10 có 2 ảnh. Mục đích là trải tập train đầu qua nhiều đoạn ghi; các ảnh cùng đoạn cách nhau ít nhất 3 giây. Vòng 0 đã duyệt đủ 20 ảnh, 47 box: `car` 37, `truck` 4, `pedestrian` 6.
- **Quy ước gán nhãn đã áp dụng**: theo `docs/GUIDELINE.md`, box ôm phần nhìn thấy, cao ít nhất 16 px trên ảnh gốc; loại xe buýt, rơ-moóc, capo xe ghi hình và người đang ngồi trên yên/đạp xe đạp. Người đứng cạnh hoặc dắt xe đạp thuộc `pedestrian`.
- **Hỗ trợ gán nhãn**: test và round0 có sử dụng gợi ý từ YOLO26n COCO, trợ lý lọc một số lỗi rõ, sau đó người học kiểm tra, chỉnh sửa và duyệt từng ảnh. Đây là quy trình có prelabel hỗ trợ, khác yêu cầu gán từ đầu của đề. XML xuất sau kiểm tra có dấu duyệt cho đủ 30 ảnh test và 20 ảnh round0. So với bản gợi ý đã lọc, round0 giữ 38 box, chỉnh tọa độ 1, thêm 8, xóa 8 theo công cụ thống kê; số đổi lớp theo phép ghép của công cụ là 0.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.704 | 0.837 | 0.828 | 0.832 | 0.901 | 0.465 | 0.744 |
| round0 | 20 | 0.769 | 0.874 | 0.838 | 0.856 | 0.921 | 0.712 | 0.673 |
| round1 | 35 | 0.772 | 0.863 | 0.889 | 0.876 | 0.948 | 0.643 | 0.724 |

Kết quả hiện có: baseline, round0 và round1. Round2 chưa train.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 49 / 9 / 0 / 8 / 9 | `d19_089.jpg`: uncertainty 0,9820, ánh nắng chói, xe đỗ dọc đường và xe nhỏ ở xa; giả thuyết: chênh sáng và vật nhỏ làm model kém chắc chắn. `d19_250.jpg`: uncertainty 0,9359. Điểm lấy từ `results/round0/scores.csv`. |
| round2 | … | … | … |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) …
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? …
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) …
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? …

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? …
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? …
