# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO). Mỗi vòng train lại từ cùng weight này trên toàn bộ nhãn tích lũy, lần lượt 20, 35 và 50 ảnh; không tiếp tục fine-tune từ model của vòng trước.
- **Bộ test:** 30 ảnh từ R04, R05, R06, mỗi đoạn 10 ảnh; 99 box gồm `car` 81, `truck` 7, `pedestrian` 11. Chốt ở commit `ccc620c3eca7abf666873657460fe32e6171d075`, trước baseline và train. SHA-256 của `labels/test.xml`: `a29d56d36eb0e30a846cc6fc7e2d179151538a4cb57e9289dc8bac4a5f96a4a0`; giữ nguyên khi so sánh mọi phase.
- **Chọn 20 ảnh vòng 0:** dùng `al.py init --seed 42`, phân bố qua 7 đoạn ghi: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh và R10 có 2 ảnh. Mục đích là trải tập train đầu qua nhiều đoạn ghi; các ảnh cùng đoạn cách nhau ít nhất 3 giây. Duyệt đủ 20/20 ảnh, 47 box: `car` 37, `truck` 4, `pedestrian` 6.
- **Tập train cuối:** 50 ảnh, 156 box: `car` 134, `truck` 9, `pedestrian` 13. Không chứa ảnh test.
- **Quy ước gán nhãn:** theo [guideline](docs/GUIDELINE.md), box ôm phần nhìn thấy và cao ít nhất 16 px trên ảnh gốc 480 × 300. Pickup thường thuộc `car`; xe buýt, rơ-moóc, capo xe ghi hình và người đang ngồi trên yên/đạp xe đạp được loại. Người đứng cạnh hoặc dắt xe đạp thuộc `pedestrian`. Không có quy ước bổ sung ngoài guideline được ghi nhận trong quá trình làm.
- **Nguồn hỗ trợ gán nhãn:** test và round0 có sử dụng gợi ý từ YOLO26n COCO, trợ lý lọc một số lỗi rõ, sau đó người học kiểm tra, sửa và duyệt từng ảnh. Đây là quy trình có prelabel hỗ trợ, khác yêu cầu gán từ đầu của đề. Round1 và round2 dùng nhãn gợi ý do model sau vòng trước tạo. Tất cả XML người học trả lại có dấu duyệt cho đủ ảnh trong từng lô. Trợ lý hỗ trợ chạy pipeline, kiểm tra tệp và tổng hợp báo cáo; không coi dự đoán tự động là nhãn đã được người học duyệt.

## 2. Kết quả từng phase

Bảng dưới được lấy nguyên từ `results/summary.md`, do `py tools/al.py summary` sinh từ các tệp `metrics.json`. Không sửa tay số liệu.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.704 | 0.837 | 0.828 | 0.832 | 0.901 | 0.465 | 0.744 |
| round0 | 20 | 0.769 | 0.874 | 0.838 | 0.856 | 0.921 | 0.712 | 0.673 |
| round1 | 35 | 0.772 | 0.863 | 0.889 | 0.876 | 0.948 | 0.643 | 0.724 |
| round2 | 50 | 0.812 | 0.871 | 0.889 | 0.880 | 0.940 | 0.776 | 0.720 |

AP50 đo ở IoU 0,50; mAP50 là trung bình AP50 của ba lớp có nhãn test. Precision, recall và F1 trong bảng dùng confidence 0,25. AP50 còn tính dự đoán confidence thấp hơn 0,25; vì vậy không tính lại AP từ CSV đã lọc ngưỡng.

Cả ba lượt train dùng 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, AdamW, `lr0=0.001`, seed 19 và cấu hình còn lại giữ nguyên trong `tools/train.py`. Chạy trực tiếp trên GPU RTX 3050 Ti 4 GB theo phương án chạy local của README; Ultralytics 8.4.215, PyTorch 2.6.0+cu124. Chỉ số test trong bảng lấy từ pipeline của lab; chỉ số validation trên tập train in trong log Ultralytics không dùng làm điểm test.

## 3. Từng vòng active learning

Số ảnh lấy từ `selections/roundN.txt`; thống kê box lấy từ `labels/roundN.edits.json`.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và giả thuyết |
|---|---:|---|---|
| round1 | 15 / 15 | 49 / 9 / 0 / 8 / 9 | `d19_089.jpg`: uncertainty 0,9820; mặt đường chói sáng, xe đỗ dọc đường và vật nhỏ ở xa. Giả thuyết: chênh sáng và vật nhỏ làm model phân vân. `d19_250.jpg`: 0,9359; có nhiều xe ở các hướng trong giao lộ. Điểm lấy từ `results/round0/scores.csv`. |
| round2 | 15 / 15 | 34 / 6 / 0 / 3 / 5 | `d19_172.jpg`: uncertainty 0,7460; nhiều xe ở các khoảng cách và hướng khác nhau tại giao lộ. `d19_237.jpg`: 0,7099; ánh sáng chiều và vùng tối. Đây là các giả thuyết từ ảnh, chưa phải phép kiểm chứng nguyên nhân. Điểm lấy từ `results/round1/scores.csv`. |

Round1 sau duyệt có 66 box (`car` 60, `truck` 2, `pedestrian` 4); round2 có 43 box (`car` 37, `truck` 3, `pedestrian` 3). Giá trị đổi lớp bằng 0 là thống kê theo quy tắc ghép box của công cụ; một cặp xóa/thêm không nhất thiết được đếm là đổi lớp.

Model xếp ảnh theo độ bất định `1 - |2c - 1|` của box, cộng tối đa ba box cao nhất rồi chia cho ba. Ảnh không có box nhận 0,5, tối đa hai ảnh như vậy mỗi vòng. Công cụ lọc khoảng cách thời gian dưới ba giây và ảnh gần trùng; giữ nguyên danh sách model chọn cho hai vòng.

## 4. Phân tích

**So sánh với baseline COCO.** Sau round2, mAP50 tăng từ 70,35% lên 81,20%, tương đương 10,84 điểm phần trăm. Precision tăng từ 83,67% lên 87,13%, recall từ 82,83% lên 88,89%, F1 từ 83,25% lên 88,00%. Tại confidence 0,25, tổng TP/FP/FN thay đổi từ 82/16/17 thành 88/13/11.

| Lớp | AP50 baseline | AP50 round2 | Chênh lệch điểm phần trăm |
|---|---:|---:|---:|
| car | 90,09% | 93,98% | +3,89 |
| truck | 46,54% | 77,62% | +31,08 |
| pedestrian | 74,43% | 71,99% | -2,43 |

**Theo lớp.** `truck` cải thiện nhiều nhất so với baseline; FP giảm từ 9 còn 1 nhưng vẫn bỏ sót 2/7 box test. `car` đạt AP50 cao nhất ở round2; so với round1, AP50 lại giảm từ 94,81% xuống 93,98%. `pedestrian` ở round2 thấp hơn baseline và còn bỏ sót 4/11 người. Tập train cuối lệch mạnh về xe con (134 box so với 9 truck và 13 người), trong khi người nhỏ, bị che hoặc khác tư thế khó phân biệt hơn. Đây là các giả thuyết phù hợp với dữ liệu; chưa đủ để kết luận nguyên nhân chỉ từ ba lượt train.

**Ví dụ lỗi ở round2.** Đối chiếu `results/round2/test_predictions.csv` với bộ test cố định theo cùng quy tắc ghép lớp và IoU 0,50; số TP/FP/FN đếm lại khớp `metrics.json`.

- **Bỏ sót:** [`d19_145.jpg`](data/test/images/d19_145.jpg), một `car` ở box `(163, 154, 185, 170)`, cao đúng 16 px. Không có dự đoán `car` đạt confidence 0,25 để ghép với box này. Giả thuyết: xe nhỏ ở xa và trong vùng tối làm confidence thấp hoặc bị bỏ qua.
- **Nhận nhầm:** [`d19_184.jpg`](data/test/images/d19_184.jpg), vùng xe buýt trắng bị cắt ở mép trái được dự đoán là `truck`, confidence 0,3327, box `(0.1, 129.7, 25.4, 175.3)`. Xe buýt không thuộc lớp cần gán của lab. Giả thuyết: chỉ thấy một phần xe lớn, cộng với ít nhãn truck, khiến model nhầm loại xe.

![Ví dụ FN và FP của round2; xanh là box test bị bỏ sót, đỏ là box dự đoán nhận nhầm](docs/evidence/round2_errors.jpg)

**Ảnh model chọn so với vòng 0.** Vòng 0 dùng seed để trải ảnh qua các đoạn ghi, không xếp theo confidence. Các vòng sau ưu tiên ảnh có dự đoán kém chắc chắn; các ví dụ nêu trên có nhiều xe, chênh sáng hoặc vật nhỏ. Việc thêm và xóa box ở cả hai vòng cho thấy vẫn cần rà toàn ảnh, kể cả vùng ngoài prelabel. mAP50 tăng qua các vòng, nhưng lớp riêng lẻ có thể giảm. Chưa có đối chứng chọn ngẫu nhiên với cùng số ảnh và cùng seed train, nên chưa thể tách lợi ích của active learning khỏi lợi ích của việc tăng dữ liệu.

## 5. Giới hạn

- **Phạm vi phép đo:** test chỉ có 30 ảnh từ ba đoạn ghi, với 7 box truck và 11 người; vài dự đoán thay đổi có thể làm AP theo lớp dao động lớn. Các ảnh trong cùng đoạn có tương quan. Kết quả chưa đại diện cho thời tiết, camera, ban đêm hoặc đường phố khác.
- **Nhãn và hỗ trợ AI:** test ban đầu có prelabel từ cùng họ model COCO rồi được người học sửa, nên có nguy cơ giữ lại thiên lệch của gợi ý. Cách làm này đã được khai báo ở mục 1; không xem việc qua checker là xác nhận tuân thủ yêu cầu tự gán từ đầu hay xác nhận chất lượng nhãn của Coach. Bộ test vẫn được giữ nguyên sau khi chốt; không sửa nhãn theo điểm model.
- **Cấu hình và đối chứng:** chỉ chạy một seed train và một cấu hình. Cùng weight/cấu hình giúp so các vòng trong bài, nhưng chưa có lặp nhiều seed, khoảng tin cậy hoặc nhánh chọn ngẫu nhiên cùng ngân sách. Điểm test chỉ dùng báo cáo, không dùng chọn hyperparameter hay sửa nhãn test.
- **Điểm dừng:** dừng sau round2 vì đã hoàn thành hai vòng active learning bắt buộc. Nộp `models/final.pt` là bản sao của model round2, vòng cuối đã train và unpack. Giữ `selections/round3.txt` và `prelabels/round3.xml` do round2 tạo; chưa gán hay train round3 vì đây là phần tự chọn, không cộng điểm.
- **Nếu có thêm hai giờ:** rà độc lập nhãn train ở các ca pickup/truck, người và cyclist; bổ sung ảnh pool có người hoặc xe chuyên dụng, thực hiện một vòng bổ sung với cùng cấu hình; thiết kế đối chứng chọn ngẫu nhiên cùng ngân sách và một tập validation độc lập cho quyết định tương lai. Không thay bộ test đã chốt của bài hiện tại.
