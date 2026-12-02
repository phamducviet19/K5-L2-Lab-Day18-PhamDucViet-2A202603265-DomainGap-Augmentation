# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603265
Link fork GitHub: https://github.com/phamducviet19/K5-L2-Lab-Day18-PhamDucViet-2A202603265-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (Tesla T4 GPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

- `test_real` (24 ảnh): 105 `car`, 28 `person` · so với nhãn gán sẵn: giữ nguyên 114, chỉnh 11, thêm 8, xóa 18.
- `real_train` (30 ảnh): 146 `car`, 16 `person` · so với nhãn gán sẵn: giữ nguyên 143, chỉnh 3, thêm 16, xóa 31.

Khi rà từng ảnh trên hai tập, YOLO26x gán sẵn gặp ba nhóm lỗi chính: (1) gán nhầm người đang đi xe đạp thành `person` trái quy tắc, ví dụ trong ảnh `r014.jpg` phải xóa box `person` của người đạp xe bên lề trái; (2) bỏ sót nhiều người đi bộ đứng sát nhau hoặc bị che khuất một phần, ví dụ ảnh `r058.jpg` có nhóm 4 người băng qua phần đường bên phải nhưng nhãn gán sẵn chỉ bắt được 1 người nên phải bổ sung thêm 3 box `person`; và (3) bỏ sót các xe đỗ ở xa hoặc gán thừa các vật quá nhỏ dưới ngưỡng 12×12 pixel.

Trường hợp khó quyết định nhất là các xe đỗ rất xa dọc lòng đường hoặc chỉ lộ một phần rất nhỏ ở sát mép khung hình và bị che sau vật khác, chẳng hạn các xe phía xa trong ảnh `r024.jpg` (phải rà kỹ để thêm 3 box `car` đủ lớn, đồng thời bỏ những xe quá nhỏ mờ) và phần mũi xe bị cắt ở mép trái ảnh `r014.jpg`. Với các trường hợp này, tôi căn theo quy tắc ngưỡng kích thước khoảng 12×12 pixel và chỉ vẽ box ôm sát đúng phần nhìn thấy.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.0 | 64.1 | 26.0 | 80.8 |
| synth_only | 31.8 | 41.3 | 22.2 | 95.5 |

Model `synth_only` đạt tới 95.5 AP50 trên ảnh mô phỏng nhưng tụt mạnh xuống còn 31.8 AP50 trên 24 ảnh thật (domain gap 63.7 điểm, Recall chỉ 25.6%). Quan sát `results/synth_only_misses.jpg`, trường hợp bỏ sót nặng nhất là ảnh `r028.jpg`: model bỏ sót toàn bộ 15/15 vật thể (viền đỏ), kể cả chiếc SUV trắng rất lớn bị cắt một phần ở mép phải, hàng ô tô đỗ trong bóng râm phía xa và người đi bộ giữa đường. Tương tự, ở ảnh `r020.jpg`, model chỉ nhận ra 2 xe đi thẳng ở giữa và 1 người cạnh cột đèn, còn hàng loạt xe van và ô tô hai bên đường đều bị bỏ sót.

Nguyên nhân đến từ sự khác biệt rõ rệt giữa hai miền dữ liệu: ảnh mô phỏng CARLA có ánh sáng khá đều, bề mặt vật thể và mặt đường phẳng sạch, nhiều ảnh có bố cục đơn giản và ít vật che khuất; trong khi ảnh đường thật có ánh sáng ngược và bóng cây tối gắt (như `r028.jpg`), vệt phản chiếu của kính lái ô tô ở phần dưới ảnh, độ nhiễu camera thật và mật độ xe/người chồng lấp hoặc bị cắt ở rìa khung hình rất cao. Ngoài ra, ở `real_only`, lớp `person` chỉ đạt 26.0 AP50 vì tập `real_train` chỉ có 16 box `person`, quá ít để model học tốt.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm gồm 6 lượt kế tiếp nhau, thay đổi có kiểm soát và bám sát kết quả từng bước:

1. **`thu1` (30 thật + 200 synthetic, không lọc, không aug):** Giả thuyết là bổ sung 200 ảnh mô phỏng sẽ giúp model có thêm mẫu `car` và `person` (đang rất thiếu ở `real_train`). Kết quả AP50 thật tăng từ 45.0 lên **51.5** (+6.5 điểm; `car` 69.1, `person` 34.0). Quyết định: trộn synthetic có hiệu quả rõ, thử lọc điều kiện ảnh mô phỏng gần ảnh thật hơn ở lượt sau.
2. **`thu2` (30 thật + 100 synthetic lọc `night=0, rain=0, fog=0`):** Giả thuyết là lọc chỉ lấy 100 ảnh ban ngày trời quang sẽ giảm khác biệt môi trường và tránh lấn át 30 ảnh thật. Kết quả AP50 thật đạt **48.4** (cao hơn `real_only` +3.4 nhưng thấp hơn `thu1` 3.1 điểm) do giảm một nửa số ảnh synthetic làm giảm độ đa dạng. Quyết định: giữ cố định tập nền 100 ảnh lọc này để đo riêng tác động của augmentation đơn giản (`thu3`) và nâng cao (`thu4`).
3. **`thu3` (nền `thu2` + chỉ augmentation đơn giản `fliplr=0.5, hsv_v=0.3, scale=0.3`):** Giả thuyết là lật ngang, đổi độ sáng và thu phóng giúp model thích nghi với góc nhìn, bóng tối và vật thể nhỏ. Kết quả AP50 thật nhảy vọt từ 48.4 lên **55.8** (+7.4 so với `thu2`), riêng `person` tăng mạnh từ 30.9 lên 41.8. Soi `results/thu3_batch.jpg` cho thấy ảnh sau lật và thu phóng (như `r059.jpg`, `r046.jpg`, `train-s-03-0009.jpg`) vẫn tự nhiên, vật thể rõ nét và khung box bám sát xe/người. Quyết định: giữ bộ augmentation đơn giản online này vì hiệu quả rất cao.
4. **`thu4` (nền `thu2` + chỉ augmentation nâng cao offline `copies=1, apply_to="synth", style="fda", paste_person=2`):** Giả thuyết là mượn phổ màu từ `real_train` (FDA) và dán thêm người cỡ nhỏ vào ảnh synth sẽ kéo miền ảnh synth gần ảnh thật và cải thiện `person`. Tuy nhiên AP50 thật chỉ đạt **48.6** (+0.2 so với `thu2`, Recall còn giảm nhẹ xuống 51.1%). Khi kiểm tra `results/thu4_augmented.jpg`, lý do hiện rất rõ: phép đổi màu FDA tạo nhiều vùng loang màu xanh dương, vàng và tím gắt bất thường trên bầu trời, mặt đường và thân xe buýt CARLA; đồng thời `paste_person` dán người nhỏ nổi lơ lửng ngay lên thân xe buýt rất thiếu tự nhiên. Quyết định: tiếp tục kiểm chứng khi kết hợp ở `thu5`, và cân nhắc bỏ offline FDA/paste nếu còn dư địa tăng mạnh hơn.
5. **`thu5` (kết hợp `real=3`, 100 synth ban ngày trời quang, aug đơn giản + `mosaic=0.7` + offline `fda`/`paste_person`, 800 bước):** Giả thuyết là tăng số lượt ảnh thật (`real=3` = 90 ảnh thật) kết hợp cả aug đơn giản, `mosaic` và tăng số bước học lên 800 sẽ tổng hợp được lợi ích. Kết quả AP50 thật tăng lên **59.6** (+14.6 so với `real_only`; `car` 75.6, `person` 43.7, Recall 62.4%).
6. **`thu6` (`real=4`, 200 synth lọc `night=0`, bỏ offline FDA/paste, giữ aug online `fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, translate=0.1, scale=0.5, mosaic=0.8`, tăng `imgsz=640`, 1000 bước):** Rút kinh nghiệm từ `thu1` (200 ảnh tốt hơn 100 ảnh) và `thu4` (offline FDA gây loang màu và ít hiệu quả), tôi bỏ `offline`, nâng lượng ảnh synth ban ngày lên 200 (`night=0`, giữ đa dạng thời tiết ban ngày), cân bằng bằng `real=4` (120 lượt ảnh thật), giữ bộ aug online + `mosaic` và tăng độ phân giải đầu vào lên `imgsz=640` để nhận diện `person` nhỏ tốt hơn. Kết quả AP50 thật vọt lên **66.4** (+21.4 so với `real_only`; `car` 80.4, `person` 52.4, Recall 66.9%, Precision 79.5%). Soi `results/thu6_batch.jpg` cho thấy ảnh ghép `mosaic` giữa ảnh thật (`r055.jpg`, `r061.jpg`, `r046.jpg`, `r056.jpg`) và ảnh synth (`train-s-03-0034.jpg`, `train-s-03-0045.jpg`) có màu sắc hài hòa, không bị biến màu gắt như `thu4`, các box bám chính xác kể cả với xe bị cắt ở mép ghép (`r061.jpg`). Trên `results/thu6_misses.jpg`, các ca bỏ sót nặng trước đây như `r028.jpg` và `r020.jpg` đã cải thiện rõ rệt (bắt đúng chiếc SUV trắng lớn ở rìa phải `r028.jpg` và phần lớn xe ở ngã tư `r020.jpg`), chỉ còn sót một số vật rất nhỏ hoặc ngược sáng mạnh.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.0 | 64.1 | 26.0 | 53.4 | 71.0 | 80.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.8 | 41.3 | 22.2 | 25.6 | 81.0 | 95.5 |
| thu6 | 120+200+0 | 1000 | 640 | 10 | 66.4 | 80.4 | 52.4 | 66.9 | 79.5 | 97.8 |
| thu5 | 90+100+100 | 800 | 480 | 10 | 59.6 | 75.6 | 43.7 | 62.4 | 77.6 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.8 | 69.8 | 41.8 | 57.9 | 77.0 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.5 | 69.1 | 34.0 | 53.4 | 75.5 | 99.8 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 48.6 | 65.9 | 31.3 | 51.1 | 78.2 | 99.5 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.4 | 65.9 | 30.9 | 53.4 | 76.3 | 99.5 |

Cấu hình được chọn là **`thu6`** (`experiments/thu6.json`), đạt **66.4 AP50** trên 24 ảnh thật, tăng **`+21.4` điểm AP50** so với baseline `real_only` (45.0 → 66.4). Trong đó, AP50 của `car` tăng từ 64.1 lên 80.4 (+16.3 điểm) và `person` tăng hơn gấp đôi từ 26.0 lên 52.4 (+26.4 điểm), đồng thời cả Recall (53.4% → 66.9%) và Precision (71.0% → 79.5%) đều cải thiện mạnh. Kết quả cho thấy việc kết hợp ảnh thật lặp hợp lý (`real=4`), ảnh synthetic lọc ban ngày đủ đa dạng (200 ảnh, `night=0`), augmentation online phù hợp (`fliplr`, HSV, `translate`, `scale`, `mosaic`) và tăng độ phân giải `imgsz=640` mang lại hiệu quả vượt trội hơn việc dùng biến đổi màu offline FDA vốn dễ gây nhiễu màu giả tạo.

Tuy nhiên, việc so sánh và chọn cấu hình trên cùng tập `test_real` chỉ gồm 24 ảnh thật có giới hạn lớn: kích thước tập đánh giá quá nhỏ (chỉ 105 `car` và 28 `person`) khiến điểm AP50 có phương sai cao và dễ chịu ảnh hưởng của yếu tố ngẫu nhiên (như seed chọn ảnh synthetic hoặc thứ tự batch). Khi chạy nhiều lượt thử nghiệm và dựa vào điểm của chính 24 ảnh này để điều chỉnh cấu hình, kết quả cuối cùng có nguy cơ bị thiên lệch chọn mô hình (selection bias / overfitting gián tiếp vào `test_real`), nên mức cải thiện thực tế trên tập ảnh chấm riêng của Coach có thể thấp hơn hoặc chênh lệch so với con số +21.4 điểm đo được ở đây.
