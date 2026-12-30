# Nhận Diện & Phân Loại Chất Lượng Hạt Gạo (Rice Quality Assessment)

Ứng dụng xử lý ảnh thuần túy (Classic Computer Vision) giúp phân đoạn, trích xuất đặc trưng và phân loại chất lượng hạt gạo trong một mẻ gạo thực tế. Dự án được chuyển đổi từ 4 phân hệ nghiên cứu trên Jupyter Notebook (`TV1`–`TV4`) thành gói module Python độc lập (`src/`) kèm giao diện Web trực quan trên **Streamlit** và đóng gói bằng **Docker**.

---

## *Tính năng chính

- **Tiền xử lý 2 nhánh (TV1):** Đưa cạnh dài ảnh về `1600 px`, giữ nguyên tỷ lệ để hạt không bị méo; khử nhiễu giữ biên (`Bilateral Filter`), tạo song song nhánh ảnh màu sạch (`color_clean` + CLAHE) và nhánh ảnh xám tăng cường tương phản/tần số (`gray_enhanced`).
- **Phân đoạn & tách hạt dính (TV2):** `MORPH_TOPHAT` làm phẳng nền sáng loang, phân ngưỡng Otsu, hình thái học và **Watershed** (lõi tính riêng từng vùng). Chỉ bỏ bụi, vệt nền mờ và đồng xu; vật tròn hoặc méo được giữ lại để TV4 xếp loại.
- **Trích xuất đặc trưng (TV3):** Tính đầy đủ vector đặc trưng gồm **Hình dạng** (`Shape`), **Màu sắc** (`RGB`, `HSV`, tỷ lệ pixel vàng/sẫm) và **Kết cấu** (`GLCM`: Contrast, Homogeneity, Energy, Correlation).
- **Phân loại 2 tầng & Thống kê (TV4):**
  - Phân loại màu sắc: `Bình thường`, `Vàng`, `Sẫm`, `Không xác định`, so với 25 hạt gần nhất trong cùng ảnh.
  - Phân loại chất lượng bằng luật if-else, xét lần lượt:

    | Thứ tự | Nhãn | Điều kiện |
    |---|---|---|
    | 1 | Không xác định | Chạm mép ảnh hoặc không đo được |
    | 2 | Tạp chất | Ngả đỏ nâu; hoặc rất sẫm mà không thuôn dài; hoặc tròn, đặc và to hơn hạt nguyên |
    | 3 | Vỡ | Ngắn hơn 0,75 chiều dài hạt nguyên trong cùng ảnh (hạt nguyên = phân vị 90), không xét màu |
    | 4 | Tệ | Rất vàng, rất sẫm, hoặc vừa vàng vừa sẫm |
    | 5 | Kém | Hơi vàng hoặc hơi sẫm |
    | 6 | Tốt | Còn lại |

  - Ảnh mẫu trong `raw_dataset/` chỉ để tham khảo, **không dùng đặt ngưỡng**, vì ảnh Tốt và các ảnh còn lại đến từ hai nguồn chụp khác nhau.
  - Xuất báo cáo thống kê số lượng, tỷ lệ `%`, ảnh kết quả `.png`, file `.csv` và báo cáo Markdown.
- **Tiện ích triển khai:** Lưu/tải preset cấu hình JSON, kiểm tra an toàn file ảnh tải lên, tùy chọn nhánh mở rộng dò tạp chất tối màu (`src/dark_impurities.py`, mặc định tắt).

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
├── Notebook/                     # 4 Jupyter Notebook nghiên cứu gốc (TV1–TV4)
│   ├── 01_Data_And_Preprocessing.ipynb
│   ├── 02_Segmentation.ipynb
│   ├── 03_Feature_Extraction.ipynb
│   └── 04_Classificatioon_Statistics_.ipynb
├── batch_dataset/                # Thư mục chứa ảnh mẻ gạo đầu vào (mount vào Docker)
├── features_dataset/             # Bảng đặc trưng do notebook TV3 xuất ra
├── tests/                        # Kiểm thử tự động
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

> **Sau khi sửa code**, chạy `run_app.bat --build` để Docker dựng lại image; nếu không, app vẫn chạy bản cũ.

Kiểm thử: `python -m unittest discover -s tests`

---

### Cách 2: Chạy trực tiếp bằng Python (không dùng Docker)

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

## *Nguồn dữ liệu

| Thư mục | Số ảnh | Nguồn | Giấy phép |
|---|---|---|---|
| `raw_dataset/Tot` | 105 | Rice Image Dataset (Basmati, Jasmine, Karacadag, mỗi giống 35 ảnh) [1] | CC0 (theo trang Kaggle) |
| `raw_dataset/` Kém, Tệ, Vỡ, Tạp chất | 395 | GrainSet, phần gạo [2] | CC BY-NC-SA 4.0 (không dùng thương mại) |
| `batch_dataset/` | 36 | Ảnh sưu tầm, **chưa xác định được nguồn gốc** | Chưa rõ |

- Nguồn của `raw_dataset/` được xác nhận bằng cách so kích thước và mã CRC32: cả 500 file đều trùng với bộ gốc.
- Nhãn Kém, Tệ, Vỡ, Tạp chất do nhóm quy đổi từ các nhãn lỗi của GrainSet: `F&S` → Kém, `SD` và `MY` → Tệ, `BN` → Vỡ, `IM` → Tạp chất.
- Thông tin EXIF còn lại trong `batch_dataset/` cho thấy ảnh chụp bằng điện thoại realme 5 Pro, từ tháng 8/2021 đến tháng 1/2022.

[1] M. Koklu, I. Cinar, Y. S. Taspinar, "Classification of rice varieties with deep learning methods", *Computers and Electronics in Agriculture*, 187, 106285, 2021. DOI: 10.1016/j.compag.2021.106285

[2] L. Fan, Y. Ding, D. Fan, Y. Wu, H. Chu, M. Pagnucco, Y. Song, "An annotated grain kernel image database for visual quality inspection", *Scientific Data*, 10, 2023. DOI: 10.1038/s41597-023-02660-8

## *Đánh giá

Chấm trên 283 hạt lấy từ 35 ảnh mẻ gạo (285 hạt được chọn, bỏ 2 khung chứa hai hạt dính nhau).

| | Precision | Recall | Số hạt |
|---|---|---|---|
| Tốt | 80,8% | 99,1% | 82 |
| Vỡ | 92,9% | 89,3% | 113 |
| Kém | 37,5% | 4,0% | 26 |
| Tệ | 100% | 1,5% | 34 |
| Tạp chất | 70,0% | 100% | 28 |

**Accuracy 85,2%** (khoảng tin cậy 95%: 80–90%); recall trung bình 5 nhãn 58,8%.

- **Cách gán nhãn:** AI (Codex) gán, rà lại một lần sau khi phát hiện lỗi ở bản đầu, rồi nhóm kiểm tra và xác nhận. Đây chưa phải nhãn do chuyên gia gán độc lập.
- Nhãn hiếm được lấy mẫu nhiều hơn tỷ lệ thật, nên các tỷ lệ trên đã nhân trọng số để ước lượng cho toàn bộ các hạt.
- Không chỉnh ngưỡng theo bộ nhãn này. Điểm chỉ tính trên các hạt máy tách được, chưa tính hạt bị bỏ sót.
- Ảnh 25–36 có vẻ chụp lại cùng một mẻ, nên sai số thật có thể lớn hơn khoảng tin cậy trên.

Chấm lại: `python evaluate_labels.py CodexAI`. Gán nhãn thêm: `python -m streamlit run label_app.py`.

## *Hạn chế

- **Kém và Tệ còn yếu**: hay lẫn với nhau và bị bỏ sót thành Tốt. Các ngưỡng màu chọn bằng quan sát.
- Hạt gãy còn dài trên 0,75 hạt nguyên bị xếp thành Tốt hoặc Kém, vì chương trình chỉ đo chiều dài, chưa nhận ra đầu bị cắt phẳng.
- Hạt vàng cam hoặc rất sẫm đôi khi bị nhầm thành Tạp chất.
- Mỗi ảnh cần có một số hạt nguyên để làm mốc; nếu cả ảnh đều là hạt gãy thì nhãn Vỡ sẽ sai.
- Ảnh trộn nhiều giống gạo dài ngắn khác nhau có thể làm hạt của giống ngắn bị xếp là Vỡ.
- Một số hạt chạm nhau chưa tách được; hạt trong mờ có thể bị đo ngắn hơn thật.
- Kích thước tính bằng pixel, chưa đổi sang mm.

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