# RubikCV — Thiết kế

## Mục đích

Đồ án computer vision tự làm, không có hạn chót. Mục tiêu là nhìn một cục rubik 3x3 thật qua webcam rồi:

1. đọc trạng thái màu (54 ô),
2. ước lượng tư thế 3D của cục rubik (cục 3D nghiêng theo cục thật trên tay — lựa chọn **A**),
3. theo dõi nước xoay theo thời gian thực, kể cả góc **xoay dở** (ví dụ R mới xoay được 37°),
4. truyền dữ liệu sang một cục rubik 3D trông như thật, cử động y như cục thật và chuyển động mượt.

Phần CV là trọng tâm. Phần 3D dùng để hiển thị. Sau này sẽ làm một app kiểu app smart cube của GAN (training, timer, PvP), nên đầu ra của hệ CV phải là **một luồng sự kiện ổn định** mà app khác có thể subscribe, giống cách smart cube gửi nước xoay qua Bluetooth.

## Mục tiêu / Không làm / Thất bại

- **Mục tiêu:** quét trạng thái ban đầu; theo dõi tư thế; nhận diện các nước U D L R F B (thuận, ngược, 180°) kèm góc xoay dở; tự sửa trạng thái (resync) bằng màu khi bỏ sót nước; hiển thị 3D giống thật; có công cụ đo độ chính xác để viết báo cáo đồ án.
- **Không làm (v1):** slice moves (M, E, S), wide moves; app training/timer/PvP; hỗ trợ cube khác 3x3; mobile.
- **Thất bại dù vẫn chạy:** cục 3D lệch trạng thái so với cục thật mà không tự phát hiện; cục 3D giật hoặc nhảy cóc; chỉ chạy được trên ảnh tổng hợp mà không chạy được với webcam thật.

## Ràng buộc

- Máy dev: Windows 11, Python 3.14, OpenCV 5.0, NumPy 2.5, Node 24.
- Một webcam thông thường (30 fps, 640x480 hoặc 1280x720).
- Giả định: cube có dán sticker trên thân đen, **hoặc** cube stickerless nhưng có khe tối giữa các viên (*lựa chọn của Claude, cần xác nhận với cube bạn đang có*).

## Các cách đã cân nhắc

| Cách | Đánh đổi | Kết luận |
|---|---|---|
| **Python (OpenCV) làm CV + trình duyệt (Three.js) làm 3D, nối bằng WebSocket** | Hai ngôn ngữ, nhưng mỗi bên dùng công cụ mạnh nhất. Luồng WebSocket chính là API cho app sau này | **Chọn** (lựa chọn của Claude) |
| Toàn bộ bằng Python (Panda3D/pyrender) | Một ngôn ngữ, nhưng 3D khó làm cho đẹp và khó tái dùng cho app | Bỏ |
| Toàn bộ trong trình duyệt (OpenCV.js/MediaPipe) | Dễ deploy, nhưng hệ sinh thái CV yếu, khó debug và đánh giá | Bỏ |

Về nhận diện nước xoay: chỉ dùng hình học (góc của tầng) thì mượt nhưng dễ trôi; chỉ so màu thì chắc chắn nhưng giật và không có góc xoay dở. **Chọn kết hợp:** dùng hình học để lấy góc xoay dở và chốt nước xoay, dùng màu để xác nhận và resync.

## Thiết kế

### Quy ước (dùng chung mọi nơi)

- **Hệ tọa độ cube:** đơn vị là 1 viên (cubie), cube nằm trong khoảng [-1.5, 1.5]³; trục +x hướng về R, +y hướng về U, +z hướng về F. Tâm các mặt luôn cố định nên trạng thái gắn với hệ này, và xoay cả cục chỉ làm đổi tư thế.
- **Chuỗi trạng thái:** 54 ký tự theo thứ tự Kociemba `URFDLB`. Mỗi mặt đánh chỉ số 0..8 theo hàng, nhìn từ bên ngoài: U có B ở phía trên; F, R, B, L có U ở phía trên; D có F ở phía trên. Ký tự là tên mặt có tâm cùng màu với ô đó.
- **Nước xoay:** mặt X xoay thuận chiều kim đồng hồ (nhìn từ mặt X) = quay −90° quanh pháp tuyến hướng ra ngoài của X. `X'` = +90°, `X2` = 180°. Góc trong sự kiện `turn` mang dấu dương theo chiều thuận.
- **Tư thế:** quaternion `[w,x,y,z]` và vector tịnh tiến `t` đưa điểm từ hệ cube sang hệ camera OpenCV (x sang phải, y xuống dưới, z hướng ra trước), đơn vị là cubie. Frontend tự đổi sang hệ Three.js bằng C = diag(1,−1,−1).

### Pipeline CV (mỗi frame)

1. **Phát hiện sticker:** lọc bilateral → Canny trên kênh L của không gian Lab → đóng hình thái học → contour → `approxPolyDP` ra tứ giác lồi, lọc theo diện tích và độ vuông.
2. **Phân loại màu:** chuyển Lab, gán vào tâm cụm gần nhất trong 6 lớp. Tâm cụm khởi tạo từ 6 sticker tâm khi quét, sau đó cập nhật dần theo EMA.
3. **Bắt cube (acquire):** cần ít nhất một lưới 3x3 đầy đủ (ghép các tứ giác lân cận, khớp homography với lưới đơn vị). Danh tính mặt suy ra từ màu tâm; góc quay trong mặt phẳng là 1 trong 4 góc khớp màu với trạng thái nhiều nhất. Sau đó chạy `solvePnP`.
4. **Theo dõi (track):** chiếu sticker dự đoán bằng tư thế trước, ghép với sticker phát hiện được theo vị trí và màu, rồi chạy `solvePnPRansac`. Các điểm inlier là phần thân cube.
5. **Góc xoay dở:** với từng tầng trong 6 tầng ngoài, tìm góc θ ∈ [−180°, 180°] sao cho các sticker của tầng đó (màu lấy từ trạng thái), khi quay θ rồi chiếu xuống ảnh, khớp với các sticker phát hiện được nhiều nhất. Quét thô 3° rồi tinh chỉnh. Tầng có điểm cao nhất và |θ| > 15° là tầng đang xoay.
6. **Máy trạng thái nhận nước xoay:** Idle → Turning khi |θ| > 15° trong 2 frame liên tiếp. Khi θ ổn định trong khoảng ±12° quanh k·90° (k ≠ 0) suốt 3 frame thì chốt nước xoay. Nếu θ quay về gần 0 thì hủy.
7. **Xác nhận và resync bằng màu:** khi Idle, nếu có hơn 2 ô nhìn thấy bị lệch so với dự đoán, kéo dài 5 frame, thì thử mọi chuỗi 1–2 nước (18 + 324 ứng viên). Nếu có chuỗi giải thích được với tối đa 1 ô lệch thì áp dụng và phát `state` với reason `resync`. Nếu không thì phát `status: lost`.
8. **Làm mượt tư thế:** bộ lọc kiểu One-Euro trên quaternion (slerp với hệ số thích nghi theo vận tốc góc).

### Quét trạng thái ban đầu

Người dùng đưa lần lượt 6 mặt, thứ tự và góc nghiêng tùy ý. Mỗi mặt được chụp khi lưới 3x3 ổn định 10 frame. Có 4⁶ = 4096 tổ hợp góc quay trong mặt phẳng; chọn tổ hợp duy nhất tạo ra trạng thái hợp lệ. Trạng thái hợp lệ nghĩa là: mỗi màu 9 ô; mọi cạnh và góc đều là viên có thật và không trùng nhau; tổng xoắn góc chia hết cho 3; tổng lật cạnh chia hết cho 2; parity hoán vị góc bằng parity hoán vị cạnh.

### Giao thức sự kiện (WebSocket `ws://localhost:8765`, JSON)

Server gửi:
- `{"type":"hello","version":1}`
- `{"type":"state","facelets":"<54>","reason":"scan|resync|reset"}`
- `{"type":"pose","q":[w,x,y,z],"t":[x,y,z],"tracking":bool,"ts":float}`
- `{"type":"turn","face":"R","angle":float}` (khi không có tầng nào đang xoay thì `face` là `null`)
- `{"type":"move","move":"R'","ts":float}`
- `{"type":"status","mode":"scan|track|lost","message":str,"faces_done":[...]}`

Client gửi: `{"cmd":"start_scan"}`, `{"cmd":"reset"}`.

### Hiển thị 3D (Three.js)

- **Vật liệu và hình khối:** 26 viên RoundedBox (cạnh 0.98, bán kính bo 0.1), thân nhựa đen `#111111`, MeshPhysical với roughness 0.4 và clearcoat 0.3. Sticker là hình vuông bo góc cạnh 0.86, bán kính bo 0.12, ép đùn dày 0.01, roughness 0.25, clearcoat 0.6. Màu chuẩn: W `#F5F5F5`, Y `#FFD500`, G `#009B48`, B `#0046AD`, R `#B71234`, O `#FF5800`.
- **Ánh sáng:** RoomEnvironment (PMREM), một đèn chính đổ bóng, tone mapping Neutral (`NeutralToneMapping`; sai khác so với ACESFilmic ban đầu, đã được duyệt, để giữ màu sticker bão hòa — commit 0d89e71), mặt đất dùng ShadowMaterial.
- **Độ mượt:** render 60 fps trong khi CV chạy khoảng 30 fps. Tư thế slerp về mục tiêu với τ = 50 ms. Góc tầng tiến về mục tiêu với τ = 40 ms. Khi nhận `move`, hoàn tất về góc chính xác trong 90 ms (ease-out) rồi bake vị trí các viên.
- **Tương tác:** có OrbitControls để kéo xem. Có chế độ demo bằng bàn phím khi không có backend.

### Công cụ phục vụ đồ án

- **Bộ dựng ảnh tổng hợp** (Python): biết sẵn đáp án đúng, dùng cho test và demo.
- **Cửa sổ debug overlay:** hiện sticker, trục tư thế, tầng đang xoay, chế độ hiện tại.
- **Calibration camera** bằng bàn cờ.
- **Ghi video và đánh giá offline:** so chuỗi nước nhận diện được với nhãn bằng khoảng cách Levenshtein, báo độ chính xác và độ trễ.

## Để lại cho người làm

Ngưỡng Canny, tham số One-Euro, giao diện màn hình quét, bố cục trang web.
