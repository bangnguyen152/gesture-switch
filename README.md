# ✦ GestureSwitch

Ứng dụng Windows chạy nền nhận diện **cử chỉ 2 tay 3D** qua webcam để:
- **Chuyển cửa sổ kiểu Alt+Tab** (xoay vòng hoặc dừng mép) với thông báo **Dynamic Island** mượt theo tần số quét màn hình (`60Hz – 240Hz`).
- **Mở / Focus ứng dụng PC & từng Profile trình duyệt** (Chrome, Edge, Brave, Cốc Cốc, Vivaldi, Firefox).
- **20 cử chỉ 3D cài sẵn** nhận tức thì không cần ghi mẫu + tự ghi dáng 3D đa góc độ.
- **Lưới kéo tùy chỉnh vùng nhận diện (ROI Grid)** ngay trên khung webcam để chỉ nhận tay trong khu vực mong muốn.
- **Lệnh nhanh & Phím tắt tùy chọn** (Play/Pause, Next/Prev, Âm lượng, Chuyển/Đóng Tab, Desktop, Khóa máy, tổ hợp phím bất kỳ).
- **Làm mát camera thông minh** (Chế độ 15/20/24 FPS, Motion-Gate bỏ qua AI khi cảnh tĩnh, tự tắt cảm biến khi rảnh, tự nhả cam khi mở Zoom/Teams/OBS hoặc game toàn màn hình).
- **Cập nhật Online 1 bấm ngay trong phần mềm** qua GitHub Releases — giữ nguyên toàn bộ cấu hình cử chỉ!

## Tải & Sử dụng nhanh (Windows 10/11 x64)
1. Tải file `GestureSwitch-vX.Y.Z-windows.zip` mới nhất tại mục **[Releases](https://github.com/bangnguyen152/gesture-switch/releases/latest)**.
2. Giải nén và chạy **`GestureSwitch.exe`** (không cần cài Python).
3. Từ các phiên bản sau, chỉ cần bấm nút **⬆️ Cập nhật** ngay trên cửa sổ phần mềm — app sẽ tự tải bản mới, thay thế và khởi động lại!

## Phát triển từ mã nguồn
```powershell
uv sync --extra dev --extra build
uv run pytest -v
uv run python -m gesture_switch.main
```
