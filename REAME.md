# Nhận Diện & Phân Loại Chất Lượng Hạt Gạo (Rice Quality Assessment)

Ứng dụng xử lý ảnh thuần túy (Classic Computer Vision) giúp phân đoạn, trích xuất đặc trưng và phân loại chất lượng hạt gạo trong một mẻ gạo thực tế. Dự án được chuyển đổi từ 4 phân hệ nghiên cứu trên Jupyter Notebook (`TV1`–`TV4`) thành gói module Python độc lập (`src/`) kèm giao diện Web trực quan trên **Streamlit** và đóng gói bằng **Docker**.

---

## *Tính năng chính

- **Tiền xử lý 2 nhánh (TV1):** Chuẩn hóa kích thước `800×800`, khử nhiễu giữ biên (`Bilateral Filter`), tạo song song nhánh ảnh màu sạch (`color_clean` + CLAHE) và nhánh ảnh xám tăng cường tương phản/tần số (`gray_enhanced`).
- **Phân đoạn & tách hạt dính (TV2):** Kết hợp `CLAHE`, `MORPH_TOPHAT`, phân ngưỡng Otsu, hỗ trợ vùng sáng/lóa (Adaptive Threshold), hình thái học và **Watershed** để tách các hạt tiếp xúc nhau; lọc vật thể lạ theo diện tích, tỷ lệ cạnh (`minAreaRect`), độ tròn (`Circularity`) và độ đặc (`Solidity`).
- **Trích xuất đặc trưng (TV3):** Tính đầy đủ vector đặc trưng gồm **Hình dạng** (`Shape`), **Màu sắc** (`RGB`, `HSV`, tỷ lệ pixel vàng/sẫm) và **Kết cấu** (`GLCM`: Contrast, Homogeneity, Energy, Correlation).
- **Phân loại 2 tầng & Thống kê (TV4):**
  - Phân loại màu sắc: `Bình thường`, `Vàng`, `Sẫm`, `Không xác định`.
  - Phân loại chất lượng: `Tốt`, `Vỡ`, `Kém`, `Tệ`, `Tạp chất`, `Không xác định` (tự động đối chiếu hồ sơ mẫu `reference_grain_features.csv` theo median/IQR hoặc dùng ngưỡng fallback).
  - Xuất báo cáo thống kê số lượng, tỷ lệ `%`, ảnh kết quả `.png`, file `.csv` và báo cáo Markdown.
- **Tiện ích triển khai:** Lưu/tải preset cấu hình JSON, kiểm tra an toàn file ảnh tải lên, tùy chọn nhánh mở rộng dò tạp chất tối màu (`src/dark_impurities.py`, mặc định tắt để khớp hoàn toàn 4 notebook gốc).

---

## *Cấu trúc thư mục

```text
rice_quality_project/
├── app.py                        # Giao diện Web Streamlit
├── src/                          # Lõi xử lý ảnh độc lập
│   ├── config.py                 # Cấu hình đường dẫn & tham số mặc định (TV1–TV4)
│   ├── preprocessing.py          # TV1: Tiền xử lý hai nhánh
│   ├── segmentation.py           # TV2: Phân ngưỡng & Watershed
│   ├── features.py               # TV3: Trích xuất đặc trưng Shape, Color, GLCM
│   ├── classification.py         # TV4: Phân loại 2 tầng & thống kê
│   ├── dark_impurities.py        # Nhánh mở rộng dò tạp chất tối màu (tùy chọn)
│   ├── visualization.py          # Vẽ contour/nhãn & chuyển đổi DataFrame
│   ├── presets.py                # Đọc/ghi preset JSON & xuất báo cáo Markdown
│   └── security.py               # Kiểm tra an toàn ảnh & chống path traversal
├── notebooks/                    # 4 Jupyter Notebook nghiên cứu gốc (TV1–TV4)
│   ├── 01_Data_And_Preprocessing.ipynb
│   ├── 02_Segmentation.ipynb
│   ├── 03_Feature_Extraction.ipynb
│   └── 04_Classificatioon_Statistics_.ipynb
├── batch_dataset/                # Thư mục chứa ảnh mẻ gạo đầu vào (mount vào Docker)
├── features_dataset/             # Chứa reference_grain_features.csv từ TV3 (nếu có)
├── presets/                      # Lưu các preset cấu hình JSON từ giao diện web
├── requirements.txt              # Danh sách thư viện Python đã khóa phiên bản
├── Dockerfile                    # Cấu hình build Docker image
├── docker-compose.yml            # Cấu hình chạy container & mount volume
├── .dockerignore
├── run_app.bat                   # Script khởi động nhanh trên Windows (ưu tiên Docker)
```

---

##  *Hướng dẫn cài đặt va chạy ứng dụng

### Cách 1: Chạy bằng Docker

Yêu cầu: Đã cài đặt **Docker Desktop** (WSL2 trên Windows).

- **Trên Windows (1 cú click):**
  Nhấp đúp vào file `run_app.bat` (hoặc chạy `cmd /k .\run_app.bat` trong PowerShell). Script sẽ tự kiểm tra Docker, khởi động container và mở trình duyệt.
  Để dừng ứng dụng, chạy lệnh `docker compose down`.

- **Bằng dòng lệnh (Windows / Linux / macOS):**
  ```bash
  # Build và khởi động lần đầu
  docker compose up -d --build

  # Xem log nếu cần kiểm tra tiến trình
  docker compose logs -f

  # Dừng container
  docker compose down
  ```

Sau khi container chạy, mở trình duyệt tại: **http://127.0.0.1:8501**

> **Lưu ý về dữ liệu mẫu TV4:** Web app có thể chạy ngay bằng ngưỡng fallback. Để đạt độ chính xác phân loại khớp hoàn toàn với notebook TV4, hãy đặt file `reference_grain_features.csv` (xuất từ notebook `03_Feature_Extraction.ipynb`) vào thư mục `features_dataset/` hoặc tải trực tiếp file CSV đó ở thanh bên trái (Sidebar) của giao diện web.

---

### Cách 2: Chạy trực tiếp bằng Python (không dùng Docker, chán đóc cơ cũng không tải về máy !)

Yêu cầu: **Python 3.10 – 3.11** (khuyên dùng môi trường ảo `.venv` hoặc `conda` để tránh lệch phiên bản NumPy/OpenCV).

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. Cài đặt thư viện
pip install --upgrade pip
pip install -r requirements.txt

# 3. Chạy ứng dụng Streamlit
streamlit run app.py --server.address 127.0.0.1
```

---

## *Thư viện chính

| Thư viện | Phiên bản | Mục đích |
| :--- | :--- | :--- |
| `numpy` | `1.26.4` | Tính toán ma trận (khóa bản 1.x để tương thích ABI với OpenCV) |
| `opencv-python-headless` | `4.10.0.84` | Tiền xử lý, hình thái học, Watershed, hình dạng & màu sắc |
| `scikit-image` | `>=0.21` | Tính đặc trưng kết cấu `GLCM` |
| `streamlit` | `>=1.38,<2` | Giao diện web tương tác |
| `pandas` / `pyarrow` | `>=2.0,<3` / `<18` | Thống kê dữ liệu và xuất bảng CSV |
| `pillow` | `>=10.0,<12` | Xác thực định dạng và an toàn ảnh đầu vào |

---

## *Thành viên thực hiện

- **TV1 — Tiền xử lý & Dữ liệu (`01_Data_And_Preprocessing.ipynb`):** Dúng Đố
- **TV2 — Phân đoạn & Tách hạt (`02_Segmentation.ipynb`):** Huy Lê
- **TV3 — Trích xuất đặc trưng (`03_Feature_Extraction.ipynb`):** Tuân Đoàn
- **TV4 — Phân loại & Thống kê (`04_Classificatioon_Statistics_.ipynb`):** Thắng SimpLord

---

## *Gợi ý `.gitignore`

Trước khi đẩy lên Git, đảm bảo bạn đã bỏ qua các thư mục rác/môi trường ảo và file log:

```gitignore
__pycache__/
*.pyc
.venv/
venv/
env/
docker_run.log
outputs/
segmented_dataset/
processed_dataset/
classification_results/
```