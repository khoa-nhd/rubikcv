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

### Quét trạng thái ban đầu

`rubikcv run` khởi động ở chế độ quét (mode `scan`). Đưa lần lượt từng mặt của khối vào camera,
thứ tự và góc xoay trong mặt phẳng tùy ý, giữ yên mỗi mặt khoảng 1 giây (10 frame) cho tới khi
số mặt đã chụp tăng lên (`faces n/6` trên giao diện web, dòng `scan` trên cửa sổ debug). Đủ 6 mặt
thì trạng thái được ghép, bộ phân loại màu được hiệu chỉnh theo màu 6 ô tâm vừa quét, và hệ thống
chuyển sang theo dõi (mode `track`). Nếu báo "invalid scan" thì quét lại cả 6 mặt; nếu báo một mặt
đã chụp "changed" thì có tầng bị xoay trong lúc quét — giữ nguyên khối và đưa lại các mặt.

Phím trên cửa sổ debug (overlay OpenCV): `s` quét lại, `r` đặt lại trạng thái đã giải, `q` hoặc
`Esc` thoát. Trên giao diện web: nút **Quét** (bắt đầu quét lại), **Reset** (đặt lại trạng thái
đã giải; khi không có backend thì xóa chế độ demo bàn phím), **Reset view** (đặt lại góc nhìn).

### Khi mất dấu (mode `lost`)

- "cube not found": không thấy khối trong 10 frame liên tiếp. Đưa khối trở lại khung hình, hệ
  thống tự bắt lại.
- "state mismatch – rescan": màu nhìn thấy không khớp trạng thái đang tin, và không có chuỗi 1–2
  nước nào giải thích được (lệch 1–2 nước thì hệ thống tự resync và phát `state` reason
  `resync`). Nhấn **Quét** (hoặc `s`) để quét lại, hoặc **Reset** nếu khối đang ở trạng thái đã giải.

## Demo không cần camera

```bash
rubikcv replay --script "R U R' U'" --wait-client --loop
```

Lệnh này dựng clip tổng hợp từ trạng thái đã giải, chờ trình duyệt kết nối rồi phát lặp lại.

## Đánh giá độ chính xác (quy trình thủ công)

1. Chạy `rubikcv calibrate` nếu chưa có `config/camera.json`.
2. Quay 5 clip, mỗi clip khoảng 20 nước, bằng `rubikcv record --out clip.mp4`:
   chậm, vừa, nhanh, ánh sáng đèn vàng, và có tay che khối. Nên bắt đầu mỗi clip từ khối đã giải
   (trạng thái đầu là `UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB`), giữ yên khối
   khoảng 1 giây ở đầu clip để hệ thống bắt được khối trước nước đầu tiên.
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
