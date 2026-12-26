# PocketVision AI — Studio Huấn Luyện & Nhận Diện AI 100% Offline Trên Điện Thoại Android

Ứng dụng di động Android cho phép bạn **tự chụp dữ liệu, tự huấn luyện (train) mạng nơ-ron sâu bằng thuật toán lan truyền ngược (Backpropagation) và nhận diện Camera trực tiếp 100% Offline** ngay trên chiếc điện thoại của mình — **không yêu cầu quyền truy cập Internet (`0` quyền mạng trong `AndroidManifest.xml`)**.

---

## 1. AI Ban Đầu Đã Có Sẵn Kiến Thức Nền Chưa?

**CÓ — Đã được nhúng sẵn 2 tầng kiến thức nền ngay bên trong file cài đặt `.apk` (hoạt động 100% không cần mạng ngay từ lần đầu mở app):**

1. **Tầng 1 — Kiến thức nền Nhận diện 1.000 vật thể phổ biến (`EfficientNet-Lite0 INT8`)**:
   - Ngay khi mới cài đặt (chưa cần chụp ảnh hay bấm Train gì cả), bạn mở tab **`3. Nhận diện`** → chọn chế độ **`Kiến thức nền (1.000 vật thể)`** là Camera đã nhận diện được ngay 1.000 nhóm đồ vật, thú cưng, cây cối, phương tiện, thiết bị...
2. **Tầng 2 — Não bộ Thị giác Nền phục vụ Tự Huấn Luyện (`MobileNetV3-Small` 1024 chiều & `MobileNetV3-Large` 1280 chiều)**:
   - Đã được huấn luyện trước trên **hơn 1,2 triệu bức ảnh ImageNet** để hiểu sẵn cạnh, góc, hình khối 3D, ánh sáng và chất liệu bề mặt.
   - Nhờ kế thừa kiến thức nền này (**Transfer Learning**), khi muốn dạy AI nhận diện **vật thể cá nhân riêng của bạn** (chìa khóa nhà bạn, chiếc cốc riêng, mẫu linh kiện, sản phẩm, thẻ cá nhân...), bạn **chỉ cần chụp 5–15 bức ảnh** và bấm **Train** trực tiếp trên điện thoại trong **1–3 giây** (thay vì phải cần hàng chục nghìn bức ảnh nếu train từ con số 0).

---

## 2. Tính Năng Chính

- **100% Offline & Bảo mật tuyệt đối**: Không khai báo `android.permission.INTERNET`. Toàn bộ ảnh mẫu, vector đặc trưng và trọng số mô hình nằm hoàn toàn trên bộ nhớ điện thoại.
- **Thu thập dữ liệu linh hoạt (`1. Thu thập`)**:
  - Tạo không giới hạn số lượng dự án AI và số nhãn (classes) động ngay trên máy.
  - Hỗ trợ **Chụp đơn**, **Chụp Liên Thanh (Burst ~3.5 ảnh/giây)** khi xoay vật thể trước camera trước/sau, hoặc **Nạp hàng loạt ảnh từ Thư viện**.
  - Tự động **Tăng cường dữ liệu 3x (Data Augmentation)**: ảnh gốc + lật gương ngang + zoom cắt vùng trung tâm & tăng tương phản.
- **Huấn luyện Mạng Nơ-ron Thật Trên Thiết Bị (`2. Huấn luyện`)**:
  - Thuật toán **Mini-batch Backpropagation** thuần Kotlin tốc độ cao với **Label-Smoothed Cross-Entropy Loss**, **Inverted Dropout**, và lịch giảm tốc độ học **Cosine Annealing**.
  - Tùy chỉnh kiến trúc mạng: `Linear Softmax`, `MLP 128 Nơ-ron`, `MLP 256 Nơ-ron`, hoặc `Deep MLP 256→128` (lên tới >360.000 tham số huấn luyện trên RAM điện thoại).
  - Tùy chỉnh thuật toán tối ưu: **`AdamW`** hoặc **`SGD + Momentum`**.
  - Hỗ trợ **Học tiếp / Tinh chỉnh (`Fine-tune`)** từ trọng số đã học khi bạn bổ sung thêm ảnh mới.
  - Đồ thị hội tụ **Loss & Accuracy** vẽ trực tiếp theo thời gian thực qua từng Epoch.
- **Nhận diện Camera Thời Gian Thực & Phát Hiện Vật Thể Lạ (`3. Nhận diện`)**:
  - Nhận diện Live qua CameraX hoặc kiểm thử trên ảnh bất kỳ từ Thư viện.
  - Tích hợp cơ chế **Phát hiện vật thể lạ (Out-of-Distribution)** kết hợp xác suất Softmax và độ tương đồng Cosine với tâm cụm đặc trưng (`Class Prototype Centroids`).
- **Xuất / Chia sẻ Mô hình (`.pvai.json`)**: Xuất toàn bộ trọng số AI bạn vừa train thành tệp `.pvai.json` để sao lưu hoặc gửi sang máy khác nạp vào chạy ngay.

---

## 3. Cài Đặt Trực Tiếp Lên Điện Thoại Android

1. Mở mục **[Releases](../../releases)** trên kho GitHub này bằng trình duyệt trên điện thoại Android của bạn.
2. Tải file **`PocketVisionAI-v1.0.0.apk`** về máy và bấm cài đặt (cho phép *"Cài đặt ứng dụng không rõ nguồn gốc"* nếu trình duyệt hỏi lần đầu).
3. Mở **PocketVision AI** và trải nghiệm ngay cả khi bật **Chế độ Máy bay (Airplane Mode)**!

---

## 4. Tự Biên Dịch Từ Mã Nguồn

```bash
./gradlew testDebugUnitTest
./gradlew assembleRelease
```

File APK đầu ra nằm tại: `app/build/outputs/apk/release/app-release.apk`.
