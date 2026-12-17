# Thiết kế: Rubik 3D "nhìn thấy là đúng", suy luận phần khuất (Observed Mirror)

- **Ngày:** 2026-12-17
- **Trạng thái:** bản nháp, chờ người dùng duyệt
- **Thay thế hướng đi của:** `2026-12-11-live-state-tracker-design.md`. Bộ tracker cũ được giữ làm nền, không bỏ.
- **Hoãn lại:** plan `2026-12-12-android-app.md`. Làm sau, khi bản laptop đã tốt.
- **Nguồn:** hội thoại ngày 2026-12-17 giữa người dùng và Claude (bản lưu cục bộ trong `data/notes/`, không đưa lên repo).

---

## 1. Vì sao có thiết kế này

**Hệ thống hiện tại** (v5/v6 cộng `Tracker`) đoán **chuỗi nước xoay** rồi tin hoàn toàn vào chuỗi đó. Các lần thử live (live-test4 đến 6) cho thấy:

| Vấn đề | Nguyên nhân gốc |
|---|---|
| Sai một nước là sai vĩnh viễn | Không có cơ chế dùng cái đang thấy để sửa lại trạng thái |
| Xoay nhanh bị mất nước | Webcam 30 fps nhoè. Bộ giải mã chỉ so màu trước và sau, nên phải đoán cả cụm nước |
| Chậm | Chạy CPU, máy chạy pin. Bộ giải mã chờ khối đứng yên mới chốt |
| Nhảy hướng khối | Hướng khối chỉ suy ra từ màu, và màu đọc kém |
| Không hiểu nước slice, wide, xoay cả khối | Bộ giải mã chỉ có 18 nước mặt |

**Nhận định chung đã chốt:** bài toán khó vì nó **khác filter mặt**. Filter mặt chỉ cần gần đúng; rubik cần **chính xác tuyệt đối** một trạng thái rời rạc, trên một vật bị che một nửa, đối xứng 24 hướng, có 6 lớp quay độc lập ở 8–12 nước/giây. Một webcam 30 fps không nhìn thấy mọi nước của người xoay nhanh. Vì thế phần thiếu phải được **suy luận**.

**Ý tưởng cốt lõi** (của người dùng): đổi cách đặt bài toán, từ "đoán chuỗi nước rồi tin nó" sang:

> **Mặt camera đang thấy là sự thật. Mặt khuất được suy luận tốt nhất có thể sao cho khớp với sự thật, và luôn là một khối rubik hợp lệ.**

## 2. Mục tiêu

**Mục tiêu sản phẩm:** một khối rubik 3D trên màn hình **trông và xoay giống hệt khối thật** trong tay người dùng, gần thời gian thực, với độ trễ hướng tới mức người nhìn không nhận ra. Sau khi giải xong, có **notation** của lượt giải.

**Thứ tự ưu tiên** (người dùng chốt):
1. **Suy luận:** quan trọng nhất.
2. **Sự thật** (đọc đúng mặt đang thấy) và **camera** (nhìn kịp): cũng rất quan trọng, vì suy luận dựa trên chúng.
3. **Notation chính xác:** làm sau, bằng phân tích video sau khi giải.

**Tiêu chí "giống thật":**
- Mặt đang thấy luôn khớp với khối thật (trừ lúc đang quay dở hoặc bị che).
- Mặt khuất là đoán tốt nhất. Đoán sai thì tự sửa khi người dùng cho camera thấy lại mặt đó.
- Trạng thái hiển thị **không bao giờ vô lý**: luôn là một cách sắp xếp hợp lệ của 20 viên.
- Xoay thì 3D **xoay mượt theo**. Chỉ **nhảy** sang trạng thái mới khi gặp khác biệt không giải thích được.

## 3. Ràng buộc

- **Phần cứng:** laptop thường cộng **webcam laptop thường** (30 fps). Không smart cube, không marker dán lên khối, không camera đặc biệt. Thiết kế phải **không phụ thuộc camera**: cắm webcam 60 fps hay điện thoại vào thì chạy tốt hơn, không cần sửa.
- **Khối:** khối thường không sticker (GAN), giống dữ liệu hiện có.
- **Không gán nhãn tay**, theo yêu cầu cố định của người dùng.
- **Điều kiện dùng:** cần **đủ đèn** và **cắm sạc**. App phải phát hiện và nhắc người dùng.
- **Riêng tư:** repo public. Không commit `data/`, `models/`, video hay ảnh có người.

## 4. Không làm (lúc này)

- App điện thoại (plan Android hoãn lại).
- Smart cube, Bluetooth.
- Bảo đảm notation đúng 100% lúc live: notation chính xác là việc của phân tích offline.
- Khối 4×4 trở lên, hoặc khối có sticker khác bộ màu chuẩn.

## 5. Kiến trúc tổng thể

```
Camera ─► Sự thật ─► Suy luận ─► Hiển thị 3D (live)
 (nhìn)   (đọc ảnh)   (đoán)
                         │
                         └─► Ghi lại ─► Phân tích sau khi giải ─► Notation, thống kê
```

Một lượt dùng gồm 4 pha:
1. **Hiệu chỉnh:** chỉnh phơi sáng, kiểm tra đèn và sạc. Chỉ làm khi mở app hoặc khi đổi phòng.
2. **Khai báo khối (inspection):** người dùng cho camera xem **2 góc đối diện** (đủ 54 ô). Máy biết chắc trạng thái đầu, và hiệu chỉnh màu theo phòng.
3. **Giải (live):** khối 3D theo khối thật. Đồng hồ bắt đầu ở nước đầu tiên.
4. **Kết thúc:** người dùng đưa một góc thấy 3 mặt đã giải. Máy báo "Solved!", dừng đồng hồ, rồi cho phép bấm "Phân tích" để lấy notation.

## 6. Lớp 1: Camera ("nhìn kịp")

- **Hiệu chỉnh phơi sáng tự động:** chọn mức phơi sáng **ngắn nhất mà vẫn đọc đúng màu**, vì phơi sáng ngắn thì ít nhoè. Dựa trên số đo đã có: với webcam hiện tại, EV −5 là mức chậm nhất còn giữ 30 fps.
- **Mở camera đúng cách:** thử Media Foundation (MSMF) trước DirectShow. Số đo trên camera USB: MSMF cho 30 fps, DSHOW chỉ 26.
- **Đọc camera ở luồng riêng, luôn lấy khung mới nhất**, không để khung xếp hàng. Dùng timestamp của camera.
- **Hướng dẫn trên màn hình:** đèn phía trước, tránh ngược sáng và chói, khoảng cách hợp lý, cầm khối sao cho thấy góc 3 mặt. Mở rộng các gợi ý đã có trong `live.py` (closer, dark, glare).
- **Coi vết nhoè là tín hiệu:** lớp đang quay bị nhoè còn lớp đứng yên thì nét. Hướng vệt nhoè cho biết chiều quay (dùng ở Lớp 2).
- **Phát hiện máy chạy pin hoặc CPU bị bóp:** đo thời gian xử lý, cảnh báo "cắm sạc", tự giảm độ phân giải xử lý khi cần.

## 7. Lớp 2: Sự thật ("đọc ảnh cho đúng")

Đầu ra cho mỗi khung:
- **Góc nghiêng khối.** Lấy từ dense pose (đã có), cộng **hướng xác định bằng ô tâm**: ô tâm không đổi chỗ, nên thấy 2 ô tâm là biết hướng. Thêm ràng buộc liên tục: cả khối không thể quay 90° trong một khung.
- **Mỗi ô đang thấy:** xác suất 6 màu **cộng trạng thái "không biết"** (bị tay che, nhoè, chói). Nói "không biết" tốt hơn đọc sai mà tưởng đúng.
- **Độ tin cậy trung thực (calibrated):** "90% chắc" phải đúng khoảng 90% số lần, vì suy luận dựa vào con số này để cân nhắc.
- **Tín hiệu chuyển động từng lớp:** lớp nào đang quay, chiều nào, góc bao nhiêu, hay cả khối đang xoay.
  - Mốc không cần ML: **optical flow** trên vùng ảnh của từng lớp. Đã biết góc nghiêng nên biết vùng của từng lớp; lớp nào có chuyển động xoay quanh trục của nó là lớp đang quay.
  - Sau đó: model "Động lực" (Mục 11.B).
- **Hiệu chỉnh màu theo phòng** ở bước khai báo: biết 54 ô là màu gì, nên học cách camera phòng này thể hiện từng màu, nhất là cặp đỏ/cam và trắng/vàng. (Lần thử `ColourBias` trước bị âm 4,3 điểm, nên lần này phải đo lại trước khi bật.)

## 8. Lớp 3: Suy luận (quan trọng nhất)

### 8.1 Biểu diễn: 20 viên, luôn hợp lệ
- Trạng thái là **8 viên góc** (vị trí cộng độ xoắn) và **12 viên cạnh** (vị trí cộng độ lật), không phải 54 ô màu rời.
- Ba luật: tổng độ xoắn góc chia hết cho 3, tổng độ lật cạnh chẵn, chẵn lẻ hoán vị góc bằng của cạnh.
- Mọi trạng thái hiển thị đều thoả 3 luật, nên **không bao giờ vô lý**.
- **Luật tự sửa lỗi đọc màu:** một viên góc đọc ra tổ hợp không tồn tại (ví dụ trắng-trắng-đỏ) thì biết ngay có ô đọc sai.

### 8.2 Mô hình xác suất
- **Ẩn:** trạng thái khối, cộng lớp đang quay dở (nếu có).
- **Quan sát:** màu các ô thấy được (kèm độ tin cậy, bỏ qua ô "không biết"), cộng tín hiệu chuyển động.
- **Chuyển trạng thái:** nước xoay, với xác suất từ **"ngôn ngữ" giải rubik** (8.3) và **giới hạn tốc độ tay** (một nước mất ít nhất khoảng 50–80 ms).
- **Thuật toán:** giữ **nhiều giả thuyết** (beam). Mỗi giả thuyết gồm trạng thái, các nước gần đây và điểm. Mở rộng từ `MoveDecoder` hiện có.
- Màn hình hiện giả thuyết điểm cao nhất. Viên nào các giả thuyết tốt còn bất đồng thì là **"chưa chắc"**.

### 8.3 "Ngôn ngữ" giải rubik
- **Mô hình nước tiếp theo:** ví dụ sau `R U R'` thì `U'` rất hay gặp, `R R'` gần như không bao giờ.
- **Nhận biết giai đoạn CFOP** từ trạng thái (cross, F2L, OLL, PLL), và dùng xác suất theo từng giai đoạn.
  - **PLL:** 21 công thức × 4 cách chỉnh mặt trên, khoảng 84 khả năng. Xoay PLL nhanh mà camera chỉ thấy nhoè thì vẫn chọn đúng bằng mặt thấy được sau đó.
  - **OLL:** 57 công thức. F2L có các mẫu quen thuộc.
- **Nhịp tay:** khoảng cách giữa các nước, và chỗ hay dừng để nhận diện.

### 8.4 Trí nhớ có độ tin cậy cho từng viên
- Viên khuất mà **không nước nào trong lời giải thích chạm tới** thì vẫn chắc chắn, dù lâu không thấy.
- Viên bị các giả thuyết bất đồng thì "chưa chắc", và được vẽ mờ.

### 8.5 Mặt thấy là sự thật: luật cập nhật
- Khi một ô đọc rõ (độ tin cậy cao, không đang quay, không bị che) trong vài khung liền, giả thuyết nào trái với nó bị **phạt nặng**.
- Mặt đang thấy luôn được ưu tiên hơn trí nhớ.

### 8.6 Trễ có chủ đích (fixed-lag)
- Máy nhìn trước 3–5 khung (khoảng 0,1–0,15 giây) rồi mới chốt hiển thị, nhờ đó đoán đúng hơn và ít phải nhảy.
- Có tham số chỉnh giữa nhanh và đúng.
- (Lần dò `lag` trước với bộ tracker cũ làm kết quả tệ hơn. Ở thiết kế này lag dùng để làm mượt hiển thị, không phải ép chốt sớm, và phải đo lại.)

### 8.7 Định vị lại khi lạc
- Khi không giả thuyết nào giải thích được cái đang thấy, giải bài toán **xếp 20 viên vào 20 chỗ**: khớp mặt đang thấy, giống trí nhớ nhất, thoả 3 luật.
  - Làm bằng bài toán gán (assignment) cộng sửa chẵn lẻ và độ xoắn.
- Kết quả trở thành giả thuyết mới. Khối nhảy một lần; các viên bị đoán được đánh dấu "chưa chắc".

### 8.8 Thấy 3 mặt thì biết được gì (đã phân tích)
- Nhìn góc 3 mặt (ví dụ U, F, R) khi 3 mặt đó đã giải:
  - **Cả 8 viên góc đều được xác định.** 7 viên thấy được ít nhất một ô và chỉ có đúng một ứng viên; viên thứ 8 (DBL) suy ra từ luật xoắn.
  - **Cạnh thì chưa:** 3 viên thấy đủ màu (UF, UR, FR). 6 viên chỉ thấy một ô, xếp thành 3 cặp có thể đổi chỗ cho nhau mà không lộ ra: {UB, UL} (đều trắng trên), {FL, DF} (đều xanh lá trước), {BR, DR} (đều đỏ bên phải). Còn 3 viên khuất hoàn toàn (BL, DB, DL) có thể đổi chỗ hoặc lật.
  - Mọi kết hợp các đổi chỗ đó **có hoán vị chẵn** (vì góc đã cố định) đều cho ra 3 mặt hoàn hảo mà khối chưa giải.
- **Thực tế vẫn hiếm:** lỗi ở tầng cuối (OLL/PLL) luôn chạm tới UF, UR hoặc góc trước-phải, nên nhìn từ góc này là lộ ra. Lỗi không lộ phải nằm ở các viên phía sau và phía dưới, mà các viên này thường đã xong từ F2L. Vì vậy trí nhớ của máy (8.4) là phần quyết định.
- **Quy tắc "Solved!":**
  - 3 mặt thấy được đã giải, và trí nhớ không có viên "chưa chắc" → **Solved!**
  - Có viên chưa chắc → **"Gần xong, xoay góc đối diện để xác nhận"**.

## 9. Lớp 4: Hiển thị

- **Lớp quay dở hiện live:** có tín hiệu chuyển động thì vẽ lớp đang quay đúng góc thật, không chờ xong nước.
- **Đuổi kịp mượt:** phải phát nhiều nước một lúc thì tăng tốc hoạt ảnh; không nhảy nếu giải thích được bằng nước xoay.
- **Hai chế độ nhìn:**
  - **gương**: nghiêng giống hệt tay cầm;
  - **cố định**: trắng trên, xanh trước. Chế độ này tránh nhầm "mirror" như ở live-test4.
- **Độ chắc chắn:** viên "chưa chắc" vẽ mờ. Viên vừa được sửa loé sáng nhẹ.
- **Máy chủ động xin nhìn:** "nghiêng cho xem mặt sau" khi có viên chưa chắc.
- **Đồng hồ** kiểu csTimer: bắt đầu ở nước đầu tiên sau khai báo, dừng khi Solved.
- Dùng lại viewer three.js hiện có (`web/`). Mở rộng giao thức sự kiện (`events.py`) để có độ chắc chắn từng viên, góc lớp quay dở và trạng thái đồng hồ.

## 10. Lớp 5: Phân tích sau khi giải (notation)

- Lúc live, tự lưu video cùng dữ liệu đọc ảnh từng khung.
- Phân tích offline, với lợi thế:
  - biết chắc **trạng thái đầu** (khai báo) và **trạng thái cuối** (đã giải);
  - xem **xuôi và ngược** (smoothing);
  - nhiều giả thuyết hơn và model nặng hơn ("thầy");
  - thêm nước **slice (M E S), wide (r u …), xoay cả khối (x y z)**.
- **Đầu ra:**
  - notation kèm thời điểm từng nước;
  - chia theo giai đoạn CFOP;
  - số nước mỗi giây (TPS), thời gian dừng nhận diện;
  - độ tin cậy từng nước; bấm vào nước nào thì xem đúng đoạn video đó;
  - xuất được sang trang dựng lại lượt giải.

## 11. Huấn luyện (không gán nhãn tay)

**Nguyên tắc:**
- Nhãn đến từ ảnh tự vẽ, ràng buộc thật (khai báo, kết thúc đã giải, luật hợp lệ) và phân tích offline.
- Ba phần train tách rời được.
- Chỉ tin số đo trên dữ liệu thật.
- Luôn giữ một bộ test thật không bao giờ dùng để train.

### A. "Nhìn"
- **Học:** lớp điểm ảnh (nền, thân, **tay**, 6 màu, **không rõ**), toạ độ 3D, độ tin cậy trung thực.
- **Ảnh tự vẽ nâng cấp:**
  - bàn tay 3D cầm khối, có nhãn tay;
  - mô phỏng webcam thật: nhiễu, độ tối, lệch màu, đo từ khung thật của người dùng (plan v7);
  - ánh sáng đa dạng.
- **Video thật nhãn tự động:** clip `collect`, video solve có notation (`data/mydata/solve`, khoảng 31 video), và mọi lượt giải có khai báo.
- **Thầy và trò:** thầy to và chậm, xem ảnh ở nhiều phiên bản rồi gán nhãn; trò nhỏ và nhanh chạy live.
- **Sau train:** chỉnh độ tin cậy (temperature scaling); lượng tử hoá INT8 nếu đo thấy không mất độ chính xác đáng kể.

### B. "Động lực" (mới)
- **Học:** từ 3–5 khung đã căn theo góc nghiêng khối, biết lớp nào quay (9 lớp), chiều, góc, hay cả khối đang xoay. Bản live chỉ nhìn quá khứ; bản offline nhìn cả hai chiều.
- **Mốc so sánh:** optical flow, không train. Model học phải vượt mốc này mới được dùng.
- **Ảnh tự vẽ chuyển động như tay người:**
  - một nước 80–150 ms, tăng tốc rồi giảm tốc;
  - các nước chồng lên nhau (corner cutting);
  - xoay cả khối;
  - **nhoè đúng vật lý:** vẽ 8–16 ảnh con trong thời gian phơi sáng rồi cộng trung bình.
- **Video thật:** video solve đã căn thời điểm từng nước (cơ chế của v6), và các lượt giải phân tích offline thành công.

### C. "Suy luận"
- **Ngôn ngữ giải rubik** (n-gram trước, model chuỗi nhỏ sau):
  - notation của người dùng;
  - **lượt giải tự sinh**: bộ giải kiểu CFOP với công thức OLL/PLL chuẩn, chạy trên hàng triệu scramble;
  - bộ dựng lại công khai, nếu giấy phép cho phép.
- **Cân bằng nguồn tin** (tin màu bao nhiêu, tin chuyển động bao nhiêu, phạt nước lạ, độ trễ): dò tự động trên dữ liệu thật đã ghi, như `eval-track`.
- **Bộ mô phỏng suy luận:** lượt giải tự sinh, cộng giả lập cái camera "đọc được":
  - mặt khuất không có;
  - tay che ngẫu nhiên;
  - màu sai theo tỉ lệ đo từ model thật;
  - mất khung khi xoay nhanh.

  Dùng nó để thử thuật toán trên hàng triệu lượt giải bằng CPU.

### Vòng lặp tự cải thiện
1. Lượt giải live có khai báo và kết thúc đã giải.
2. Phân tích offline. **Chỉ giữ lượt giải được giải thích trọn vẹn**: đúng đầu, đúng luật, kết thúc đã giải.
3. Nhãn tự động: màu, góc nghiêng, thời điểm và chiều từng nước, notation.
4. Train lại Nhìn, Động lực và Ngôn ngữ.
5. Model live tốt hơn, quay lại bước 1.

Chống "dạy lại lỗi của chính mình": chỉ nhận lượt giải được ràng buộc thật xác nhận, và luôn chấm trên bộ test riêng.

## 12. Đo đạc

| Chỉ số | Ý nghĩa |
|---|---|
| Độ đúng **mặt thấy được** (từng ô, từng khung) | Sự thật có thật sự đúng |
| Độ đúng **mặt khuất** | Suy luận tốt tới đâu |
| % thời gian **khối 3D đúng hoàn toàn** | Trải nghiệm tổng thể |
| **Thời gian tự sửa** sau khi sai | Sai bao lâu thì đúng lại |
| **Độ trễ** từ nước xoay tới lúc hiển thị | Gần mức không cảm thấy chưa |
| **Số lần nhảy** mỗi lượt giải | Độ mượt |
| Khoảng cách notation offline so với thật | Độ chính xác phần notation |
| "Solved!" báo sai hoặc báo sót | Độ tin cậy kết thúc |
| Độ trung thực của độ tin cậy | Suy luận có thể dựa vào sự thật tới đâu |

- Mọi chỉ số được **chia theo tốc độ xoay** (chậm, vừa, nhanh) và theo mức sáng.
- **Dữ liệu đo:** clip `collect` (trạng thái đã biết), video solve có notation, các lượt live có khai báo và kết thúc.
- **Hạ tầng:** mở rộng `eval-moves`, `eval-track`, `eval-live`.
- **Không hứa trước con số;** mỗi giai đoạn báo cáo bằng số đo.

## 13. Rủi ro

| Rủi ro | Cách đỡ |
|---|---|
| Phòng tối, màu sai, "tự sửa" thành sai | Hiệu chỉnh khi mở app, gợi ý đèn, hiệu chỉnh màu lúc khai báo, trạng thái "không biết" |
| Nhầm đỏ/cam, trắng/vàng | Hiệu chỉnh theo phòng, luật hợp lệ |
| Tay che | Lớp "tay" và trạng thái "không biết" |
| Máy chạy pin, chậm | Phát hiện, cảnh báo, giảm độ phân giải |
| Xoay cả khối bị tưởng là xoay lớp | Optical flow: mọi lớp chuyển động như nhau, cộng ràng buộc góc nghiêng |
| Xoay quá nhanh, 30 fps không đủ | Ngôn ngữ CFOP, trễ có chủ đích, mặt thấy được tự sửa. Nếu vẫn không đủ thì cho phép cắm camera nhanh hơn |
| Model tự học lỗi của mình | Chỉ nhận nhãn được ràng buộc thật xác nhận; bộ test riêng |
| Làm nhiều rồi mới phát hiện giới hạn (bài học từ trước) | **Bước 0** đo nền trước mọi việc; mỗi giai đoạn có cổng đo |

## 14. Lộ trình

| Bước | Nội dung | Kết quả thấy được | Cổng đo để đi tiếp |
|---|---|---|---|
| **0. Đo nền** | Đo trên dữ liệu có sẵn: độ đúng từng ô và độ trung thực của độ tin cậy; optical flow có phân biệt được lớp đang quay; ngôn ngữ CFOP giúp bộ giải mã bao nhiêu (offline) | Biết ý nào đáng làm trước | Báo cáo số đo, người dùng duyệt |
| **1. Suy luận** | Biểu diễn 20 viên với 3 luật, bộ mô phỏng, ngôn ngữ CFOP, dò tham số, định vị lại | Suy luận tốt trên mô phỏng và trên dữ liệu đã ghi | Độ đúng mặt khuất và thời gian tự sửa tốt hơn tracker cũ |
| **MVP 1** | App laptop: hiệu chỉnh, khai báo, mặt thấy là sự thật, nhiều giả thuyết, viên mờ, định vị lại, Solved!, hai chế độ nhìn | Khối 3D trông giống thật, tự sửa | Thử live với người dùng |
| **2. Nhìn v7** | Webcam thật, tay, không rõ, chỉnh độ tin cậy | Sự thật đúng hơn trong phòng thật | Độ đúng mặt thấy được tăng trên test thật |
| **MVP 2** | Động lực (optical flow, rồi model), lớp quay dở hiện live, trễ có chủ đích | Xoay nhanh đúng và mượt hơn | Số lần nhảy và độ trễ giảm |
| **MVP 3** | Ghi hình, phân tích sau khi giải, notation, đồng hồ, thống kê | Notation mỗi lượt giải | Khoảng cách notation trên video solve |
| **MVP 4** | Vòng lặp dữ liệu, thầy và trò, INT8, camera tốt hơn (tuỳ chọn), app điện thoại (plan Android) | Càng dùng càng giỏi | Các chỉ số tăng theo từng vòng |

## 15. Quyết định đã chốt hôm nay

1. Chạy trên **laptop với webcam thường**. Không smart cube, không marker.
2. **Mặt thấy là sự thật; mặt khuất suy luận;** khối luôn hợp lệ (20 viên, 3 luật).
3. **Suy luận quan trọng nhất;** camera và sự thật cũng rất quan trọng.
4. **Xoay mượt theo;** chỉ nhảy khi gặp khác biệt không giải thích được.
5. **Thấy góc 3 mặt đã giải** là đủ để báo Solved, trừ khi máy đang không chắc.
6. **Notation lấy sau khi giải** bằng phân tích video. Live ưu tiên trải nghiệm.
7. Bắt đầu bằng **Bước 0 (đo nền)**, rồi **suy luận**, trước mọi việc khác.
8. Plan Android hoãn lại (MVP 4).

## 16. Câu hỏi còn mở

- **Bước khai báo:** bắt buộc mỗi lượt, hay cho phép bỏ qua khi khối bắt đầu từ trạng thái đã giải (rồi người dùng tự xáo)?
- **Ngôn ngữ CFOP:** người dùng giải theo CFOP đầy đủ (full OLL/PLL) hay 2-look? Điều này ảnh hưởng tới bộ công thức đưa vào mô hình.
- **Độ trễ mặc định** giữa nhanh và đúng: chốt sau khi đo ở MVP 2.
- **Dùng bộ dựng lại lượt giải công khai:** phải kiểm tra giấy phép trước.
