# RubikCV

RubikCV là hệ thống thị giác máy tính (Python + OpenCV) theo dõi một khối Rubik thật qua webcam:
phát hiện sticker, ước lượng tư thế khối, nhận diện từng nước xoay và đẩy sự kiện (pose, move,
state, status) qua WebSocket tới giao diện web 3D (`web/`).

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e .[dev]
cd web && npm install
```

## Chạy

```bash
rubikcv calibrate               # hiệu chỉnh camera bằng bàn cờ 9x6 (Space: chụp, Enter: tính)
rubikcv run                     # camera -> pipeline -> WebSocket (ws://localhost:8765)
npm --prefix web run dev        # giao diện web
```

Mở http://localhost:5173.

## Demo không cần camera

```bash
rubikcv replay --script "R U R' U'" --wait-client --loop
```

Lệnh này dựng clip tổng hợp từ trạng thái đã giải, chờ trình duyệt kết nối rồi phát lặp lại.

## Đánh giá độ chính xác (quy trình thủ công)

1. Chạy `rubikcv calibrate` nếu chưa có `config/camera.json`.
2. Quay 5 clip, mỗi clip khoảng 20 nước, bằng `rubikcv record --out clip.mp4`:
   chậm, vừa, nhanh, ánh sáng đèn vàng, và có tay che khối.
3. Ghi nhãn: file `clip.moves.txt`, mỗi dòng một nước (`R`, `U'`, `F2`...); dòng trống và dòng bắt đầu bằng `#` bị bỏ qua.
4. Chạy đánh giá với trạng thái 54 ký tự của khối lúc bắt đầu clip:

```bash
rubikcv eval clip.mp4 clip.moves.txt --state <54 ký tự>
```

   Trước khi so sánh, mặc định cả nhãn lẫn kết quả được gộp "X X" / "X' X'" thành "X2"
   (một nước X2 chậm có thể được nhận thành hai nước X, trạng thái vẫn đúng); thêm `--no-merge`
   để so nguyên văn.
5. Ghi kết quả vào `docs/eval-results.md`: accuracy, số chèn/xóa/thay, fps xử lý và độ trễ chốt
   nước (commit latency). Độ trễ chốt nước của mỗi nước = thời gian trong clip từ frame đầu tiên
   tầng xoay nằm yên đúng vị trí (trong ±12° quanh k·90°) tới frame phát sự kiện `move`, cộng
   thời gian xử lý frame đó; riêng phần chờ chốt đã là khoảng 60 ms. `n/a` nghĩa là không nhận
   được nước nào. Đây không phải thời gian xử lý một frame (xem fps).
   Mục tiêu: clip chậm và vừa đạt >= 95%. Lỗi lặp lại thì thêm test hồi quy dùng frame thật trong `tests/fixtures/`.

## Kiểm thử

```bash
python -m pytest
```
