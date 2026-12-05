# Thiết kế: tìm tư thế cube bằng tương ứng dày đặc (M1, sau vòng 1)

Bổ sung cho [spec v2](2026-12-03-rubik-cv-v2-learned-design.md). Thiết kế này thay **cách tìm tư thế** của mô hình nhìn (mục 1, đầu ra 1 của spec). Các phần khác của spec giữ nguyên.

## Mục đích và lý do

Người dùng muốn thấy trên màn hình một **cube 3D chạy theo cube thật theo thời gian thực**:
- nghiêng hay xoay cả cục thì hình 3D nghiêng và xoay theo;
- vặn tầng thì hình 3D vặn đúng tầng đó.

Mọi phần đó đều cần **tư thế 3D của cube ở gần như mọi khung hình**. Đây đúng là chỗ đang hỏng.

**Số đo hiện tại** trên 5 clip thật (`data/clips`, chỉ chấm sau mốc `scrambled_at`):

| Model | Tìm thấy cube | Dựng được tư thế |
|---|---|---|
| v1 | 99% | 4,4% |
| v2 (sau vòng 1 làm ảnh giả lập thật hơn) | 100% | 4,8% |

- Đầu ra phân đoạn màu của v2 đã tốt rõ.
- Mô hình chỉ dò **8 góc** của cube. Khi người dùng cầm trực diện, chỉ lộ khoảng 4 góc, và ngón tay che bớt.
- PnP cần ≥ 4 góc đúng, nên gần như luôn thất bại.
- Vòng 1 đã làm ảnh giả lập thật hơn rất nhiều mà tư thế không nhích. Lý do: góc bị che là che thật. Ảnh đẹp hơn không làm góc hiện ra.

## Mục tiêu / Không làm / Thất bại

**Mục tiêu**
- Dựng được tư thế ở ≥ 90% khung hình thật có cube trong `data/clips`, kể cả khi tay che và khi cầm trực diện.
- Sai số quay ≤ 5° trên ảnh giả lập giữ lại (held-out).
- Tầng đang xoay không làm hỏng tư thế của phần đứng yên.
- Đủ nhanh để giữ 30 fps.

**Không làm**
- Không đổi bộ suy luận nhiều giả thuyết, giao thức hay frontend.
- Không đổi định dạng manifest hay công cụ `collect`.
- Không bắt người dùng gán nhãn tay.

**Thất bại dù chạy được**
- Tư thế nhảy giữa các hướng tương đương (cube "lật" 90° trên màn hình) mà không có lý do thật.
- Tư thế chỉ đúng trên ảnh giả lập, không đúng trên clip thật.

## Ràng buộc

- Toàn bộ thời gian mỗi khung hình ≤ 15 ms (mạng + RANSAC) trên Intel Core Ultra 7 255H, CPU, onnxruntime.
- Train trên Kaggle (GPU miễn phí) với cùng notebook. Dữ liệu ≤ khoảng 3 GB mỗi bộ.
- Rubik stickerless, tâm có logo. Bảng màu đo ở vòng 1. Tâm cố định màu: U trắng, R đỏ, F xanh lá, D vàng, L cam, B xanh dương.

## Các cách đã cân nhắc

| Cách | Ý tưởng | Đánh đổi |
|---|---|---|
| **A. Vòng 2 giả lập** | Tay thật hơn, che nhiều hơn, vẫn dò 8 góc | Rẻ, nhưng không sửa được việc góc bị che thật. Vòng 1 đã cho thấy hướng này gần như không nhích. |
| **B. Tương ứng dày đặc + PnP-RANSAC** *(chọn)* | Mỗi điểm ảnh thuộc cube đoán toạ độ 3D của nó trên bề mặt cube. Tư thế dựng từ hàng trăm cặp điểm ảnh ↔ điểm 3D. | Phải đổi head của mạng, bộ sinh nhãn và bộ suy tư thế. Đổi lại, mảnh cube nào không bị che cũng góp thông tin, và phần tầng đang xoay tự rơi vào nhóm điểm loại bỏ (outlier) của RANSAC. |
| **C. Bỏ tư thế 3D, đọc lưới 3×3 từng mặt** | Tìm mặt hướng về camera rồi đọc 9 ô | Đơn giản, nhưng không có tư thế liên tục cho hình 3D chạy theo, và không theo được nghiêng hay vặn tầng. Trái mục tiêu. |

**Chọn B.** Người dùng giao cho Claude chọn, với mục tiêu là hình 3D chạy theo như thật. B là cách duy nhất nhắm thẳng vào chỗ hỏng mà vẫn giữ tư thế 3D liên tục. Đây cũng là cách các hệ ước lượng tư thế vật bị che khuất và có đối xứng thường dùng (họ EPOS, NOCS, PVNet).

## Thiết kế

### 1. Đối xứng của cube: hình học trước, danh tính sau

- Về **hình dạng**, cube giống nhau qua 24 phép quay. Một mặt không nhìn rõ tâm thì không thể biết đó là mặt U hay mặt F.
- Thiết kế tách hai việc:
  1. **Hình học (mạng):** đoán toạ độ bề mặt **theo nghĩa đối xứng**. Nhãn huấn luyện là toạ độ 3D thật trong hệ thân cube. Loss lấy **min trên 24 phép quay đối xứng**, tính một lần cho mỗi ảnh, không tính riêng từng điểm ảnh. Nhờ vậy mạng được tự chọn một đại diện nhất quán trong cả ảnh. Kết quả của PnP là một tư thế R_sym, đúng tới một trong 24 phép quay.
  2. **Danh tính (sau mạng, không học):** chọn 1 trong 24 ứng viên R_sym·g bằng cách chấm điểm màu kỳ vọng so với xác suất màu của head phân đoạn đã có.
     - Ưu tiên các ô tâm, vì màu tâm cố định, cộng logo trên tâm trắng.
     - Khi có trạng thái 54 ô từ bộ suy luận thì dùng cả 54 ô.
     - Thêm một số hạng liên tục theo thời gian: ứng viên gần tư thế khung trước nhất được cộng điểm.
     - Danh tính chỉ được đổi khi bằng chứng màu vượt ngưỡng. Việc này chặn kiểu thất bại "lật 90° vô cớ".

### 2. Đầu ra mới của mạng

Encoder MobileNetV3 + decoder UNet giữ nguyên. Lưới đầu ra giữ 64×64 trên ảnh cắt 256×256.

- **Thêm head `coord`:** 3 kênh, toạ độ (x, y, z) trong hệ thân cube, chuẩn hoá về [-1, 1]. Mỗi cạnh cube dài 2 đơn vị.
  - Chỉ có nghĩa ở điểm ảnh thuộc thân hoặc ô màu (lớp phân đoạn ≥ 1).
  - Loss: L1 có mặt nạ, lấy min trên 24 phép đối xứng cho mỗi ảnh, như mục 1.
- **Thêm head `conf`:** 1 kênh, độ tin cậy của từng điểm `coord`. Nhãn là sai số `coord` sau khi đã chọn phép đối xứng tốt nhất (dạng logit hoặc aleatoric, người làm chọn).
- **Giữ:** `seg`, `block`, `angle`.
- **Giữ head `heat`/`vis`** của 8 góc, để làm phương án dự phòng và để so sánh. Có thể bỏ sau M1 nếu B thắng rõ.

**Khi đang vặn tầng.** Nhãn `coord` của điểm ảnh thuộc tầng đang quay lấy toạ độ **sau khi quay ngược tầng đó về vị trí đứng yên**, tức là toạ độ trong hệ thân. Khi đó:
- các điểm thuộc phần đứng yên khớp một tư thế duy nhất;
- các điểm thuộc tầng quay lệch đi đúng một góc quanh trục của tầng.

RANSAC lấy tư thế từ nhóm điểm khớp lớn nhất, tức phần đứng yên. Nhóm điểm loại bỏ còn lại cho thêm một ước lượng góc tầng, bổ sung cho head `angle`. Việc dùng ước lượng này là tuỳ chọn ở M1.

### 3. Từ đầu ra ra tư thế (bộ suy luận mỗi khung)

1. Lấy các điểm ảnh có lớp phân đoạn ≥ 1 và `conf` cao. Lấy tối đa khoảng 300 điểm, chọn ngẫu nhiên có trọng số theo `conf`.
2. Chạy `cv2.solvePnPRansac` (EPnP hoặc SQPnP) với K của toàn khung hình.
   - Ngưỡng outlier khoảng 2–3 px trên khung hình gốc.
   - Cần ≥ 30 điểm khớp và ≥ 2 mặt khác nhau, hoặc 1 mặt nhưng có đủ trải rộng.
3. Tinh chỉnh bằng Levenberg–Marquardt trên các điểm khớp (`solvePnPRefineLM`).
4. Chọn danh tính theo mục 1, ra `Pose` theo đúng kiểu hiện tại. Các hàm phía sau như `facelet_probs` và tracker dùng tiếp, không phải sửa.

**Ngân sách thời gian:** RANSAC trên 300 điểm tốn khoảng 1–2 ms. Mạng hiện tại tốn khoảng 9–10 ms (p50).

### 4. Nhãn trong dữ liệu giả lập

- Renderer GL hiện đã có một lượt vẽ ra `fid` (mặt nào) cho từng điểm ảnh. Thêm một lượt vẽ ra **toạ độ thân (x, y, z)** cho từng điểm ảnh, đã quay ngược tầng đang xoay như mục 2.
- Hạ mẫu xuống 64×64 bằng cách lấy điểm ảnh ở tâm mỗi ô lưới. Không lấy trung bình, để không trộn toạ độ ở mép.
- Lưu cạnh các nhãn hiện có. Định dạng cụ thể do người làm chọn, ví dụ PNG 16-bit hoặc `.npy` nén. Mục tiêu: một bộ 100 nghìn mẫu vẫn ≤ khoảng 3 GB.
- Tay che: điểm ảnh tay thuộc lớp 0 (nền), không có nhãn `coord`. Cách xử lý giống phân đoạn hiện tại.
- Giữ mọi thay đổi vòng 1: bảng màu đo, tay cầm, tư thế cầm, khung rộng.

### 5. Đánh giá

- **Ảnh giả lập (giữ lại):**
  - sai số quay (độ, sau khi chọn danh tính) và sai số dịch;
  - tỉ lệ khung dựng được tư thế;
  - tỉ lệ chọn sai danh tính.
- **Ảnh thật (`eval-known` trên `data/clips` và các clip mới quay bằng `collect`):**
  - tỉ lệ dựng được tư thế (mục tiêu ≥ 90%);
  - màu đúng kiểu strict (mục tiêu chung của M1 vẫn là ≥ 97% khi đứng yên);
  - `eval-known` dùng tư thế mới. Nếu cần so sánh thì thêm tuỳ chọn để dùng tư thế từ 8 góc.
- **Kiểm tra bằng mắt:** công cụ `run` hoặc một bản xem lại clip vẽ khung cube 3D đè lên video. Người dùng xem được hình 3D có bám cube thật không.

## Những gì người dùng đã quyết

- Mục tiêu: hình 3D chạy theo cube thật, cả nghiêng, xoay cả cục và vặn tầng.
- Giao cho Claude chọn hướng kỹ thuật. Claude chọn B.
- Không gán nhãn tay. Dữ liệu thật đến từ `collect` (bắt đầu từ cube đã giải, có mốc `scrambled_at`).

## Lựa chọn của Claude

- Tách hình học đối xứng (mạng) khỏi danh tính (chấm điểm màu và tính liên tục). Lý do: cube có 24 hướng giống nhau, ép mạng đoán đúng danh tính khi tâm bị che chỉ sinh ra nhãn mâu thuẫn.
- Giữ head 8 góc trong M1 làm phương án dự phòng và để so sánh.
- Toạ độ của tầng đang quay được quay ngược về hệ thân, để RANSAC tự tách phần đứng yên.
- Không làm thêm vòng ảnh giả lập riêng. Dữ liệu mới chỉ thêm nhãn `coord` trên cùng bộ sinh của vòng 1. Đây được tính là vòng cải thiện thứ 2 của M1 theo spec.

## Trả lời câu hỏi của reviewer

1. **Vùng cắt lượt 2 lấy từ đâu** *(lựa chọn của Claude)*:
   - Có tư thế ở khung trước: chiếu khối cube theo tư thế đó, lấy hình vuông bao quanh nhân hệ số `BOX_SCALE` hiện có.
   - Không có: lấy hình vuông bao các điểm ảnh mà lượt 1 phân đoạn là cube (lớp ≥ 1, thành phần liên thông lớn nhất), nhân `BOX_SCALE`.
   - Bỏ hẳn việc phụ thuộc vào 8 góc (`MIN_CORNERS`) khi chọn vùng cắt. Áp dụng như nhau cho `eval-known` và vòng lặp chạy thật.
2. **Logo** *(lựa chọn của Claude)*: rubik GAN của người dùng chỉ có logo ở tâm trắng, và logo nằm chung lớp phân đoạn 1 nên không tách riêng được. Vì vậy ở M1 việc chọn danh tính **chỉ dựa vào màu và tính liên tục**, không dùng logo. Nếu sau này thấy hay nhầm danh tính giữa các hướng thì thêm kênh logo.
3. **Mẫu số của mục tiêu ≥ 90%:** dùng `pose_rate` của `eval-known`, tức số khung có tư thế chia cho mọi khung được chấm (chỉ tính sau `scrambled_at`).
4. **Tầng giữa và hai tầng (M/E/S, r…):** hệ thân là hệ của phần đứng yên lớn nhất, theo đúng mô hình trạng thái ở mục 3 của spec. Ví dụ với M, hai tầng ngoài đứng yên là hệ thân. Bộ sinh dữ liệu ghi nhãn `coord` theo đúng quy ước này.
5. **15 ms:** chỉ tính mạng + RANSAC + chọn danh tính. Bộ suy luận nhiều giả thuyết có ngân sách riêng, theo spec.
6. **Đánh giá giả lập:** người làm tự chọn (tách `--val-frac` hay sinh một bộ riêng).

## Để lại cho người làm

- Trọng số giữa các loss và cách chuẩn hoá `conf`.
- Định dạng lưu nhãn `coord`.
- Các tham số RANSAC chính xác và quy tắc "đủ trải rộng".
- Công thức điểm chọn danh tính, cùng ngưỡng đổi danh tính.
- Có tinh chỉnh từ weights v2 hay train lại từ đầu.
