# RubikCV v2 — Nhận diện bằng mô hình học máy và suy luận nước xoay

Thay cho phần "Pipeline CV" và "Quét trạng thái ban đầu" của [bản thiết kế v1](2026-12-03-rubik-cv-design.md). Các quy ước (hệ tọa độ, chuỗi `URFDLB`, nước xoay, tư thế), giao thức WebSocket và phần hiển thị 3D của v1 giữ nguyên, trừ những chỗ ghi rõ dưới đây.

## Mục đích và lý do

Bản v1 tìm ô bằng cạnh và khe tối giữa các ô. Với cục rubik thật của người dùng thì cách này hỏng. Đó là GAN **stickerless**, không có viền đen, chỉ có khe mảnh, và ô tâm có logo. Bằng chứng trên video webcam thật:

- Các ô cùng màu nằm cạnh nhau bị dính lại thành một vùng.
- Trên mặt đồng màu (cube đã giải), khe ngang chỉ làm ảnh tối đi 3–5%. Đã thử 3 cách sửa ngưỡng và cả 3 đều thất bại.
- Bước quét chỉ chạy được khi giữ từng mặt thẳng và đứng yên.

Người dùng muốn thứ khác hẳn: **xoay kiểu speedcubing** (khoảng 8–10 nước mỗi giây), cầm nghiêng tùy ý, mà cục 3D vẫn xoay y hệt, **rất chính xác** và **nhanh**. Khi thấy sai lệch, hệ thống phải tự đoán lại và tính lại trạng thái.

Đây vẫn là đồ án computer vision tự làm, không có hạn chót. Phần suy luận nước xoay là phần có chiều sâu của đồ án.

## Mục tiêu / Không làm / Thất bại

**Mục tiêu**

- Đọc tư thế cube, góc xoay dở của tầng đang xoay và màu mọi ô nhìn thấy. Phải chạy được khi cầm nghiêng bất kỳ, bị tay che một phần, bị nhòe do chuyển động, mặt đồng màu, và dưới ánh sáng phòng bình thường.
- Nhận diện **mọi loại nước** (người dùng yêu cầu):
  - 18 nước tầng ngoài;
  - nước tầng giữa M, E, S;
  - nước xoay hai tầng (r, l, u, d, f, b, kể cả dạng Rw);
  - lật cả cục x, y, z;
  - mỗi loại có đủ dạng thuận, ngược và 180°.
- Theo dõi trạng thái 54 ô suốt một lần giải speedcubing. Giữ nhiều giả thuyết song song và **tự sửa** khi bằng chứng sau mâu thuẫn với giả thuyết đã chọn.
- Có hai cách lấy trạng thái ban đầu:
  - **Bắt đầu từ cube đã giải:** bấm Reset.
  - **Quét tự do:** xoay cả cục trong tay cho camera thấy đủ các mặt, ở góc nào cũng được.
- Có số đo khách quan cho báo cáo đồ án: độ chính xác màu, sai số tư thế, độ chính xác nước xoay theo từng tốc độ, độ trễ.

**Không làm**

- App training, timer, PvP.
- Cube khác 3x3.
- Chạy trên điện thoại.
- Đọc nước xoay qua Bluetooth (hướng C đã bị loại vì phần nhận diện không còn là computer vision).

**Thất bại dù vẫn chạy**

- Trạng thái 3D sai mà không tự phát hiện, hoặc không tự sửa khi mặt bị sai đã hiện rõ trước camera.
- Chỉ đạt trên ảnh giả lập, không đạt trên webcam thật của người dùng.
- Mô hình nặng đến mức hệ thống chạy dưới 30 khung hình/giây hoặc giao diện bị giật.
- Chỉ chạy được khi giữ yên hoặc khi xoay chậm.

## Ràng buộc (đã đo trên máy người dùng)

- **Webcam:** tối đa **30 fps**, cả 640x480 lẫn 1280x720, qua cả DirectShow và MSMF. Không có chế độ 60 fps.
- **Máy:** Intel Core Ultra 7 255H (16 nhân, GPU tích hợp Intel Arc, có NPU), 15 GB RAM, **không có GPU NVIDIA**.
- **Nơi huấn luyện:** chạy trên **Kaggle Notebooks**. Kaggle có khoảng 30 giờ GPU mỗi tuần, có hiện quota, mỗi phiên tối đa 12 giờ, dùng 2×T4 hoặc P100, và cần xác minh số điện thoại. Colab miễn phí của người dùng là phương án dự phòng, vì quota của nó không công bố và hay bị ngắt khi để không.
- **Nơi sinh ảnh giả lập:** render tại máy, vì có 16 nhân. Chạy mô hình (inference) cũng làm tại máy.
- **Môi trường:** Windows 11, Python 3.14, OpenCV 5.0. Đã kiểm tra: có wheel Windows cho Python 3.14 của `onnxruntime` 1.32, `openvino` 2026.5 và `torch` 2.15. Vì vậy inference dùng chung venv của project, không cần interpreter thứ hai. `onnxruntime-openvino` thì không có, nên nếu muốn chạy trên GPU Intel hoặc NPU thì dùng thẳng thư viện `openvino`.
- **Cube:** GAN stickerless, nhựa màu liền khối, khe tối rất mảnh, tâm có nắp logo (nắp trắng có logo nổi). Màu chuẩn: trắng, vàng, xanh lá, xanh dương, đỏ, cam.
- **Giới hạn vật lý:** ở 8–10 nước/giây và 30 fps, mỗi nước chỉ nằm trong khoảng 3 khung hình, và các khung đó bị nhòe. Ngoài ra một số nước không bao giờ thấy trực tiếp, ví dụ B hay D khi camera nhìn từ phía trước và trên. Các nước đó chỉ suy ra được từ tác động của chúng lên các ô nhìn thấy về sau, từ chuyển động, và từ xác suất các chuỗi nước hay gặp.

## Các cách đã cân nhắc

| Cách | Đánh đổi | Kết luận |
|---|---|---|
| **A. Mô hình học máy nhìn từng khung + bộ suy luận chuỗi nước xoay giữ nhiều giả thuyết** | Tốn công nhất: cần dữ liệu, huấn luyện trên Colab, đánh giá kỹ. Nhưng là hướng duy nhất chịu được stickerless, nhòe, nghiêng, và có cơ chế tự sửa | **Người dùng chọn** |
| B. Giữ cách tìm ô bằng cạnh và khe, chỉ thêm bộ suy luận | Rẻ, nhưng tầng nhìn đã hỏng ngay cả khi cube đứng yên (có bằng chứng). Bộ suy luận không cứu được đầu vào sai | Loại |
| C. Đọc nước xoay qua Bluetooth (GAN smart cube), camera chỉ lo tư thế | Chính xác nhất, nhưng phần nhận diện nước xoay không còn là CV, không hợp đồ án | Loại |

## Thiết kế

### Tổng thể

```
webcam 30fps ──► [Mô hình nhìn] ──► tư thế + góc tầng + xác suất màu từng điểm ảnh
                                         │
                                         ▼
                 [Bộ suy luận nhiều giả thuyết] ──► state / move / turn / pose (giao thức v1)
                         ▲          │
            tiên nghiệm chuỗi nước  └──► sự kiện sửa sai khi đổi giả thuyết
```

### 1. Mô hình nhìn (mỗi khung hình)

- **Đầu vào:** một vùng cắt vuông quanh cube, phóng về khoảng 256x256. Vị trí vùng cắt lấy từ tư thế ở khung trước. Khi chưa bắt được cube thì dùng cả khung hình thu nhỏ.
- **Đầu ra (các head của cùng một mạng):**
  1. **Heatmap 8 góc của cube** kèm độ hiện (visibility) của từng góc. Đi qua PnP để ra tư thế thân cube.
  2. **Phân đoạn từng điểm ảnh:** nền, thân/khe, và 6 màu (8 lớp, có xác suất). Màu của từng ô được lấy bằng cách chiếu ô đó theo tư thế, cùng góc tầng nếu đang xoay, rồi gộp xác suất các điểm ảnh bên trong ô. Nhờ vậy mặt đồng màu không còn là vấn đề: không cần tách được 9 ô, chỉ cần biết hình học của cube.
  3. **Tầng đang xoay và góc của nó:** phân loại 6 tầng ngoài + "không xoay", cộng hồi quy góc (sin/cos). Đây là gợi ý ban đầu. Góc cuối cùng được tinh chỉnh bằng cách khớp phân đoạn màu, giống ý tưởng của `vision/turn.py` hiện có nhưng làm trên xác suất dày đặc.
- **Kiến trúc:** encoder nhẹ kiểu MobileNet/EfficientNet-lite cộng decoder kiểu UNet, khoảng 2–5 triệu tham số. Huấn luyện bằng PyTorch, xuất ONNX, chạy bằng onnxruntime. Thử cả CPU và OpenVINO (GPU Intel hoặc NPU), chọn bên nào nhanh hơn.
- **Ngân sách thời gian:** toàn bộ mô hình ≤ 15 ms/khung trên máy người dùng, để cả hệ thống giữ được 30 fps.

### 2. Dữ liệu huấn luyện

- **Ảnh giả lập (phần lớn dữ liệu)**, nâng cấp từ `sim/synth.py`:
  - Viên bo góc, nhựa màu liền khối, khe tối mảnh có độ rộng ngẫu nhiên, nắp logo ở tâm.
  - Đổ bóng có phản xạ gương và lóa (đã thấy lóa làm nhạt màu trên video thật).
  - Ánh sáng và tông màu ngẫu nhiên.
  - Nền lấy từ ảnh phòng thật của người dùng và ảnh đa dạng khác.
  - Bàn tay hoặc ngón tay che ngẫu nhiên.
  - Nhòe chuyển động của cả cục và của riêng tầng đang xoay.
  - Mô phỏng nén YUV 4:2:0 và nhiễu cảm biến, để khe mảnh trông giống trên webcam thật.
  - Mỗi ảnh có sẵn nhãn chính xác: góc cube, tư thế, mặt nạ màu, tầng và góc xoay.
- **Ảnh thật (để tinh chỉnh và để đánh giá), gán nhãn tự động bằng "căn chỉnh cưỡng bức"** *(lựa chọn của Claude, để người dùng tốn ít công nhất)*:
  - Người dùng chỉ cần quay mình thực hiện các chuỗi nước đã biết trước: chuỗi xáo do chương trình sinh, chuỗi thuật toán, cả các thuật toán có M, r và lật cục.
  - Vì chuỗi nước đã biết, bộ suy luận chạy ở chế độ ép phải theo đúng chuỗi đó. Nó chỉ còn phải tìm **thời điểm** của từng nước.
  - Từ đó suy ra nhãn trạng thái, tư thế và khối đang xoay cho từng khung hình, rồi dùng chính các nhãn này để tinh chỉnh mô hình.
  - Chỉ những khung có độ tin cậy cao mới được nhận làm nhãn.
  - Người dùng không phải click tay, trừ khi phải sửa vài khung lỗi.
- **Video trên mạng:**
  - Các trang reconstruction như reco.nz và luồng reconstruction trên diễn đàn speedsolving.com có chuỗi nước đầy đủ của rất nhiều lần giải thật.
  - Phần **văn bản** chuỗi nước dùng tự do được, để học tiên nghiệm n-gram ở mục 3.
  - Phần **video** đi kèm (chủ yếu trên YouTube) về lý thuyết có thể gán nhãn bằng căn chỉnh cưỡng bức như trên. Nhưng tải video YouTube trái điều khoản của YouTube, và video thường thiếu đoạn đầu (trang reconstruction có ghi điều này).
  - Vì vậy video trên mạng không phải nguồn dữ liệu chính. Chỉ dùng video có giấy phép cho phép tải, nếu tìm được.
- **Tham khảo (prior art):** [cubevision](https://github.com/10FX/cubevision), Apache-2.0.
  - Mô hình: detector SSDLite + reader MobileNetV4, đọc 6×9 màu ô, cờ đang xoay và hướng cube; tìm nước bằng beam search.
  - Dữ liệu: huấn luyện trên 646 nghìn ảnh render bằng Blender (có tay 3D, ánh sáng, nhòe), có công bố weights (68 MB).
  - Họ chưa công bố độ chính xác trên video thật, và mô hình được làm cho cube dán sticker.
  - Việc đầu tiên của M1 là chạy thử weights của họ trên khung hình thật của người dùng để có một mốc so sánh. Nếu đủ tốt, có thể khởi đầu từ weights đó rồi tinh chỉnh cho rubik stickerless, ghi nguồn đầy đủ trong báo cáo.

### 3. Bộ suy luận nhiều giả thuyết (phần "đoán và tính lại")

- **Mô hình trạng thái cho mọi loại nước** *(lựa chọn của Claude)*:
  - Trạng thái gắn với **thân cube**, tức các viên đang không xoay. Vị trí tâm mặt không còn cố định mà là một phần của trạng thái: tâm có thể đổi chỗ khi xoay M, E, S hoặc xoay hai tầng.
  - Hướng của cả cục so với camera là một trong 24 hướng, lấy từ tư thế.
  - Mỗi nước tầng giữa hoặc hai tầng đều tương đương "nước tầng ngoài + lật cả cục". Ví dụ: `M` = `R L' x'`, `r` = `L x`.
  - Vì vậy về mặt hình học, mô hình nhìn chỉ cần thấy **phần đang đứng yên và phần đang quay**: một khối gồm 1 hoặc 2 tầng liền nhau quay quanh một trục, hoặc tầng giữa quay quanh trục.
  - Bộ suy luận đặt tên nước: dựa vào phần nào giữ nguyên tư thế liên tục với khung trước. Với nước tầng giữa, xét hai tầng ngoài cùng đứng yên còn tâm thì quay. Lật cả cục là khi toàn bộ cube quay mà không có tầng nào quay riêng.
  - Đầu ra "tầng đang xoay" của mô hình nhìn vì thế là: trục (x/y/z) × khối quay (một tầng ngoài, hai tầng, hoặc tầng giữa), cộng góc.
- **Một giả thuyết gồm:** trạng thái 54 ô (theo thân cube), hướng cube, khối đang xoay (hoặc không), góc của khối đó, và điểm số (log-xác suất).
- **Mỗi khung hình:**
  - Với mỗi giả thuyết, dựng các màu kỳ vọng ở các ô đang nhìn thấy, rồi so với xác suất màu mô hình đưa ra, có tính đến độ tin cậy của mô hình.
  - Đầu ra tầng và góc của mô hình góp vào xác suất chuyển trạng thái.
- **Rẽ nhánh:** khi có dấu hiệu bắt đầu xoay, sinh các giả thuyết cho các nước có thể. Giữ K giả thuyết tốt nhất (beam, ví dụ K = 64–256).
- **Tiên nghiệm chuỗi nước:** mô hình n-gram về xác suất các chuỗi nước khi giải kiểu CFOP, học từ danh sách thuật toán và lời giải công khai. Nó giúp đoán các nước không nhìn thấy hoặc bị nhòe, ví dụ sau `R U R'` rất có thể là `U'`.
- **Chốt nước có độ trễ:** sự kiện `move` chỉ được phát khi một giả thuyết vượt trội rõ ràng. Độ trễ chốt tối đa khoảng 250 ms. Sự kiện `turn` cho hình 3D mượt vẫn phát ngay theo giả thuyết tốt nhất hiện tại.
- **Tự sửa:** nếu về sau giả thuyết tốt nhất đổi sang một nhánh khác với các nước đã chốt, phát `state` với reason mới là `"correction"` và trạng thái mới. Frontend xử lý giống `resync`. Điều kiện bắt buộc: khi một mặt bị suy sai hiện rõ trước camera, trạng thái phải được sửa trong vòng 1 giây.
- **Khi mất dấu:** cube rời khung hình, hoặc mọi giả thuyết đều kém. Khi đó phát `status: lost` và khôi phục bằng tìm kiếm rộng hơn quanh trạng thái cuối, như `tracking/resync.py` đang làm nhưng sâu hơn.

### 4. Lấy trạng thái ban đầu

- **Reset về cube đã giải:** đúng thói quen speedcuber, xáo bằng tay từ trạng thái đã giải. Bộ suy luận theo dõi luôn cả lúc xáo.
- **Quét tự do:** người dùng xoay cả cục trong tay. Bộ suy luận gộp màu các ô nhìn thấy theo tư thế, từ mọi góc, cho đến khi đủ 54 ô với độ tin cậy cao. Sau đó chọn trạng thái hợp lệ có xác suất cao nhất (dùng lại `cube/validate.py`). Cách này thay cho `tracking/scan.py`.

### 5. Thay đổi giao thức và frontend

*(Lựa chọn của Claude.)*

- `hello.version` tăng lên **2**, vì hai thay đổi dưới đây phá định dạng v1.
- Khi tự sửa, server phát `{"type":"state","facelets":"<54>","reason":"correction","revised":{"undo":k,"moves":[...]}}`:
  - `undo`: số nước đã phát trước đó nay bị rút lại, tính từ nước cuối.
  - `moves`: các nước thay thế, theo thứ tự.
  - App timer/PvP sau này dùng hai trường đó để sửa lịch sử nước. Frontend 3D chỉ cần snap về `facelets`, giống `resync`.
- `status.mode` `"scan"` nay là quét tự do. `faces_done` thay bằng `coverage` (số ô đã chắc chắn, từ 0 đến 54).
- Các sự kiện còn lại giữ nguyên như v1.

### 6. Giữ, thay, bỏ trong code hiện tại

- **Giữ:** `cube/*`, `events.py`, `server.py`, `tracking/filters.py` (One-Euro), `eval/*`, `web/*`, `vision/camera.py`, `vision/calibrate.py`.
- **Thay:**
  - `vision/stickers.py` và `vision/faces.py` thay bằng mô hình nhìn.
  - Tư thế (`vision/pose.py`) tính từ góc mô hình đưa ra.
  - `vision/turn.py` và `tracking/recognizer.py` thay bằng bộ suy luận.
  - `tracking/scan.py` thay bằng quét tự do.
- Đường ống cũ được giữ lại song song cho đến khi v2 vượt nó trên bộ đánh giá, sau đó xóa.

### 7. Đánh giá và các mốc

Mỗi mốc có số đo để quyết định đi tiếp hay không. Các con số mục tiêu dưới đây là đề xuất của Claude.

| Mốc | Nội dung | Đạt khi |
|---|---|---|
| M1 | Ảnh giả lập stickerless thực tế + mô hình v0 huấn luyện thuần giả lập | Trên ≥ 200 khung thật có nhãn: màu ô nhìn thấy đúng ≥ 97% khi đứng yên; góc cube lệch ≤ 4 px trung vị |
| M2 | Công cụ gán nhãn + tinh chỉnh bằng ảnh thật + chạy ONNX trong pipeline | Màu đúng ≥ 99% khi đứng yên, ≥ 95% khi nhòe; ≤ 15 ms/khung; 30 fps đầu-cuối |
| M3 | Bộ suy luận nhiều giả thuyết + tiên nghiệm n-gram + tự sửa | Trên clip có nhãn: ≥ 99% nước đúng ở ≤ 4 nước/giây; ≥ 95% ở tốc độ speedcubing; mặt bị suy sai được sửa ≤ 1 s sau khi hiện rõ; trạng thái cuối lần giải đúng trong ≥ 90% lần giải |
| M4 | Quét tự do | Quét xong ≤ 15 s xoay tay tự nhiên, trạng thái đúng ≥ 95% lần |

**Cách chấm điểm nước xoay** *(lựa chọn của Claude)*:

- Độ chính xác nước xoay được tính trên chuỗi nước **sau khi đã áp dụng mọi lần sửa**.
- Đo riêng thêm hai số:
  - độ chính xác **lần chốt đầu** (trước khi sửa);
  - số lần sửa trên mỗi 100 nước.
- Một lần sửa không bị tính là lỗi. Nó là cái giá để có kết quả cuối đúng, và hai số đo riêng ở trên cho thấy cái giá đó lớn đến đâu.

**Khi trượt mục tiêu** *(lựa chọn của Claude)*:

- Các con số là mục tiêu để nhắm tới, không phải điều kiện cứng.
- Trượt một mốc thì làm thêm tối đa hai vòng: phân tích lỗi, sửa dữ liệu hoặc mô hình. Nếu vẫn trượt, dừng lại và mang số liệu ra bàn với người dùng trước khi hạ mục tiêu hay đổi hướng.
- Đường ống cũ vẫn dùng được cho đến khi M2 đạt.

Clip đánh giá được quay bằng cách người dùng thực hiện một chuỗi xáo được sinh ngẫu nhiên và một lần giải thật. Nhãn nước xoay của chuỗi xáo đã biết trước. Lần giải được gán nhãn bằng công cụ xem lại chậm.

## Để lại cho người làm

- Kiến trúc mạng cụ thể, các hàm loss, siêu tham số.
- Cách nâng cấp renderer: giữ numpy/OpenCV và thêm đổ bóng, hay dùng Blender hoặc pyrender.
- Kích thước beam, dạng chính xác của hàm điểm và tiên nghiệm.
- Định dạng dữ liệu và cách tổ chức notebook Colab.
- Giao diện công cụ gán nhãn.
