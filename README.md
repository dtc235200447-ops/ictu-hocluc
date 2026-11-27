# Phân loại xếp loại học lực của sinh viên dựa trên dữ liệu học tập

Ứng dụng Streamlit dự báo bốn mức học lực trong một học phần từ dữ liệu học tập của sinh viên. Gói mã nguồn gồm dữ liệu đã tiền xử lý từ Open University, mô hình đã huấn luyện và kết quả thực nghiệm.

## Chạy trên VS Code (Windows)

1. Giải nén file ZIP. Trong VS Code, chọn **File → Open Folder** và mở thư mục `EDM_HocSinh_app` có file `app.py`.
2. Cài Python 3.12. Trong VS Code, chọn **Terminal → New Terminal**. Chạy từng dòng dưới đây và chờ dòng trước hoàn tất.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

3. Mở [http://localhost:8501](http://localhost:8501) trên máy đang chạy ứng dụng. Bấm **Đăng ký tài khoản** và nhập thông tin thử, ví dụ MSSV `DTC123456789`, email `demo@example.com`, mật khẩu tự chọn từ 6 ký tự và chọn khoa. Quay lại đăng nhập rồi mở **Học máy**.
4. Chọn **Dự báo** để thử nhập dữ liệu hoặc **Kết quả thực nghiệm** để xem bảng so sánh, ma trận nhầm lẫn và độ quan trọng của các đặc trưng.

Giữ Terminal mở khi sử dụng. Dùng **Ctrl+C** trong Terminal để dừng ứng dụng. Nếu Streamlit hiển thị cổng khác, mở địa chỉ `Local URL` mà Terminal cung cấp.

## Các tệp phục vụ đề tài

| Tệp hoặc thư mục | Nội dung |
| --- | --- |
| [KET_QUA.md](KET_QUA.md) | Báo cáo bốn nhiệm vụ, nguồn dữ liệu, thiết kế thí nghiệm và phân tích kết quả. |
| [data/students.csv](data/students.csv) | 813 dòng từ học phần CCC, kỳ 2014J, đã gán đủ bốn nhãn. |
| [data/nguon_oulad.json](data/nguon_oulad.json) | Nguồn, giấy phép, SHA-256 và số dòng qua các bước lọc. |
| [prepare_oulad.py](prepare_oulad.py) | Ghép các bảng OULAD và tạo CSV có bốn đặc trưng. |
| [main.py](main.py) | Huấn luyện, kiểm định chéo và xuất các bảng đánh giá. |
| [ket_qua/](ket_qua/) | Kết quả từng fold, ma trận của năm thuật toán, ma trận tập kiểm tra và độ quan trọng đặc trưng. |

## Tái tạo kết quả

Chạy lệnh dưới đây trong Terminal của thư mục dự án để huấn luyện lại từ CSV đi kèm.

```powershell
.\.venv\Scripts\python.exe main.py
```

Để dựng lại CSV từ đầu, tải [ZIP gốc của OULAD tại UCI](https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip) và đặt tên là `oulad.zip` trong thư mục dự án. Giữ nguyên tệp ZIP gốc khi chạy hai lệnh sau.

```powershell
.\.venv\Scripts\python.exe prepare_oulad.py oulad.zip
.\.venv\Scripts\python.exe main.py
```

Để dùng tập CSV khác, chuẩn bị các cột `ChuyenCan`, `KiemTra`, `BaiTap`, `HoatDongLMS`, `HocLuc` theo đơn vị mô tả trong báo cáo. Mỗi lớp cần ít nhất 7 mẫu và phải có mặt trong cả tập huấn luyện lẫn tập kiểm tra sau khi chia.

```powershell
.\.venv\Scripts\python.exe main.py --data du_lieu_lop.csv
```

Lệnh huấn luyện cập nhật mô hình và các tệp trong `ket_qua`. Báo cáo `KET_QUA.md` ghi lại kết quả của bộ dữ liệu OULAD đi kèm.
