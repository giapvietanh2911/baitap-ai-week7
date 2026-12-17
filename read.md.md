# Bài tập Tuần 7: AI hoạt động như thế nào? - Từ hệ chuyên gia đến học máy và học sâu

## 1. Giới thiệu
Repository này chứa mã nguồn và báo cáo hoàn thành bài tập **Buổi 8 (Week 7)** — phân biệt hệ chuyên gia, học máy, học sâu và thực hành phân loại hoa Iris bằng `scikit-learn` (so sánh k-NN và MLP).

---

## 2. Trả lời câu hỏi Thảo luận

### Câu 1: Khi nào nên dùng hệ chuyên gia thay vì học máy?
Nên ưu tiên sử dụng **hệ chuyên gia** (dựa trên luật NẾU–THÌ) khi:
- **Tri thức rõ ràng, ổn định và phạm vi hẹp:** Các quy tắc nghiệp vụ đã được chuyên gia nắm rõ, ít thay đổi theo thời gian (ví dụ: tư vấn thuế, cấu hình máy tính, chẩn đoán lỗi thiết bị).
- **Ít dữ liệu hoặc không có dữ liệu gán nhãn:** Hệ chuyên gia không cần nhiều dữ liệu huấn luyện vì tri thức do con người trực tiếp mã hóa.
- **Yêu cầu khả năng giải thích cao:** Khi cần biết chính xác *tại sao* hệ thống đưa ra kết luận (chỉ ra cụ thể luật nào đã áp dụng).
- **Cần kiểm soát chặt chẽ hành vi và hậu quả khi sai lớn.**

### Câu 2: Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?
- **Cần rất nhiều dữ liệu vì:**
  - Mạng nơ-ron học sâu có rất nhiều tham số (hàng triệu đến hàng tỷ trọng số). Nếu dữ liệu ít, mô hình rất dễ bị **quá khớp (overfitting)** — học vẹt tập huấn luyện nhưng dự đoán kém trên dữ liệu mới.
  - Khả năng tự động trích xuất đặc trưng trên dữ liệu phi cấu trúc (ảnh, tiếng nói, văn bản) đòi hỏi một lượng lớn ví dụ đa dạng.
- **Cần năng lực tính toán lớn (GPU/TPU) vì:**
  - Quá trình huấn luyện (lan truyền tới, lan truyền ngược, hạ gradient) qua nhiều vòng lặp (epoch) đòi hỏi thực hiện hàng loạt phép nhân ma trận lớn.
  - GPU/TPU hỗ trợ nhân ma trận song song, giúp rút ngắn đáng kể thời gian huấn luyện và suy luận so với CPU.

---

## 3. Thực hành: Demo phân loại hoa Iris bằng scikit-learn

Mã nguồn trong file `demo_iris.py` thực hiện:
1. Tải bộ dữ liệu Iris (150 mẫu, 4 đặc trưng, 3 loài hoa).
2. Chia tập `train/test` theo tỷ lệ `70/30` (`random_state=42`, `stratify=y`).
3. Chuẩn hóa đặc trưng bằng `StandardScaler` (chỉ fit trên tập train).
4. Huấn luyện và đánh giá hai mô hình: **k-NN (`k=5`)** và **MLP (`hidden_layer_sizes=(16, 8)`)**.

### Kết quả chạy thực nghiệm (trên Google Colab)
| Mô hình | Độ chính xác (Test Accuracy) |
| :--- | :---: |
| **k-NN (k = 5)** | **0.911 (91.1%)** |
| **MLP (16, 8)** | **0.956 (95.6%)** |

**Nhận xét:**
- Cả hai mô hình đều đạt độ chính xác cao trên bộ dữ liệu nhỏ và sạch như Iris.
- Trong lần chạy này với dữ liệu đã chuẩn hóa, **MLP (95.6%)** cho độ chính xác cao hơn **k-NN (91.1%)**, cho thấy khả năng học ranh giới phân loại hiệu quả hơn của mạng nơ-ron.

---

## 4. So sánh ba phương pháp AI

| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
| :--- | :--- | :--- | :--- |
| **Nguồn tri thức** | Luật do chuyên gia viết | Học từ dữ liệu có cấu trúc | Tự học đặc trưng từ dữ liệu thô |
| **Dữ liệu cần** | Ít | Vừa phải | Rất nhiều |
| **Giải thích** | Rõ ràng | Trung bình | Khó |
| **Chi phí cập nhật** | Sửa luật thủ công | Huấn luyện lại | Huấn luyện lại, cần GPU |
| **Phù hợp với** | Luật ổn định, phạm vi hẹp | Dữ liệu bảng, nhãn đủ | Ảnh, tiếng nói, ngôn ngữ |