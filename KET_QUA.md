# Phân loại xếp loại học lực của sinh viên dựa trên dữ liệu học tập

## 1. Bài toán phân loại đa lớp

Trong khai phá dữ liệu giáo dục, dữ liệu đánh giá quá trình và dấu vết học tập trực tuyến có thể giúp ước lượng kết quả cuối học phần. Bài toán này là phân loại có giám sát. Mỗi mẫu là một sinh viên trong một học phần và nhận một trong bốn nhãn Giỏi, Khá, Trung bình, Yếu. Bốn nhãn có thứ tự tự nhiên. Các thuật toán trong thí nghiệm học trực tiếp các nhãn đa lớp, còn ma trận nhầm lẫn giúp nhận biết mô hình sai sang lớp nào.

| Thuật toán | Nguyên lý và cấu hình |
| --- | --- |
| KNN | Gán nhãn theo đa số của 15 láng giềng gần nhất. Chuẩn hóa giúp các đặc trưng khác đơn vị có thang đo so sánh được. |
| SVM | Học biên phân cách giữa các lớp. Kernel RBF hỗ trợ ranh giới phi tuyến. SVC huấn luyện các bộ phân loại theo từng cặp lớp. |
| Decision Tree | Chia dữ liệu theo các ngưỡng trên đặc trưng để tăng độ thuần của từng nút. Giới hạn độ sâu là 5. |
| Random Forest | Huấn luyện 150 cây từ các mẫu bootstrap và xét một tập con đặc trưng ở mỗi lần chia. Dự đoán dựa trên xác suất lớp trung bình của các cây. Độ sâu tối đa là 7. |
| Gaussian Naive Bayes | Ước lượng xác suất theo từng lớp với giả định các đặc trưng độc lập có điều kiện và mỗi đặc trưng có phân phối Gaussian trong một lớp. |

## 2. Xây dựng bộ dữ liệu và gán nhãn

Dữ liệu được trích từ **Open University Learning Analytics Dataset (OULAD)** của Open University, học phần CCC kỳ 2014J. Lấy dữ liệu quá trình từ ngày 0 đến ngày 125 tính từ đầu học phần, tương đương 18 tuần. CCC kỳ 2014J có hai bài kiểm tra CMA, hai bài tập TMA đến hạn trong cửa sổ này, cùng điểm thi cuối kỳ ghi nhận sau cửa sổ.

| Cột | Cách dựng | Vai trò |
| --- | --- | --- |
| `ChuyenCan` | 10 × số ngày có tương tác LMS / 126, làm tròn 2 chữ số. Đây là chỉ báo chuyên cần trực tuyến từ dấu vết LMS. | Đầu vào |
| `KiemTra` | Trung bình điểm hai bài CMA (máy chấm), đổi từ thang 100 sang thang 10. | Đầu vào |
| `BaiTap` | Trung bình điểm hai bài TMA (giảng viên chấm), đổi từ thang 100 sang thang 10. | Đầu vào |
| `HoatDongLMS` | Tổng số lượt tương tác `sum_click` trong 126 ngày. | Đầu vào |
| `DiemThiCuoiKy` | Điểm Exam sau cửa sổ quan sát, đổi sang thang 10. | Cơ sở gán nhãn |
| `HocLuc` | Một trong bốn lớp theo ngưỡng điểm thi dưới đây. | Nhãn mục tiêu |

Mã dựng dữ liệu ghép điểm với lịch đánh giá theo `id_assessment`. Mã ghép log LMS theo học phần, kỳ và mã sinh viên. Từ 2.498 sinh viên đăng ký, 1.168 người có điểm thi cuối kỳ hợp lệ. Giữ 813 người trong số đó có đủ bốn điểm quá trình nộp trong cửa sổ quan sát. Loại điểm được chuyển từ kỳ trước và điểm thiếu hoặc ngoài thang. Mã sinh viên được bỏ khỏi CSV đầu ra.

| Nhãn | Điểm thi cuối kỳ, thang 10 | Số mẫu |
| --- | --- | ---: |
| Giỏi | Từ 8,5 đến 10 | 257 |
| Khá | Từ 7,0 đến dưới 8,5 | 173 |
| Trung bình | Từ 5,5 đến dưới 7,0 | 145 |
| Yếu | Dưới 5,5 | 238 |

Các ngưỡng là quy ước của đề tài để đánh giá học lực theo kết quả một học phần. Bộ CSV là bản dẫn xuất từ OULAD. Các bước ghép, lọc, tổng hợp, quy đổi và tạo nhãn có trong `prepare_oulad.py`. Toàn bộ thông tin nguồn và mã kiểm tra ZIP gốc nằm trong [data/nguon_oulad.json](data/nguon_oulad.json).

## 3. Huấn luyện và so sánh bằng Stratified K-Fold

1. Chia phân tầng 80/20 với seed 42 để có 650 mẫu phát triển và 163 mẫu kiểm tra giữ riêng.
2. Phân tầng 5 fold có xáo trộn trên 650 mẫu. Cả năm mô hình dùng chung các fold. Mỗi mẫu có đúng một dự đoán ngoài fold để lập ma trận nhầm lẫn của từng thuật toán.
3. Áp dụng `log(1 + số lượt LMS)` cho KNN, SVM và Gaussian Naive Bayes để giảm độ lệch của số lượt truy cập. Chuẩn hóa các đặc trưng cho KNN và SVM bằng `StandardScaler` trong `Pipeline`. Mọi tham số tiền xử lý cần học được fit trong phần huấn luyện của từng fold.
4. Xếp mô hình theo F1 macro trung bình, dùng Accuracy trung bình nếu đồng hạng. Đánh giá mô hình được chọn trên 163 mẫu giữ riêng. Sau đánh giá, huấn luyện lại cùng cấu hình trên toàn bộ 813 mẫu để tích hợp vào ứng dụng.

Accuracy là tỉ lệ dự đoán đúng. Với từng lớp, F1 là trung bình điều hòa của Precision và Recall. F1 macro lấy trung bình F1 của bốn lớp với trọng số bằng nhau, giúp kết quả so sánh phản ánh cả những lớp ít mẫu hơn.

| Thuật toán | Accuracy trung bình ± ĐLC | F1 macro trung bình ± ĐLC |
| --- | ---: | ---: |
| Random Forest | 0,5477 ± 0,0225 | **0,4660 ± 0,0308** |
| Naive Bayes | 0,5338 ± 0,0318 | 0,4436 ± 0,0365 |
| Decision Tree | 0,5123 ± 0,0321 | 0,4383 ± 0,0336 |
| SVM | 0,5477 ± 0,0331 | 0,4376 ± 0,0270 |
| KNN | 0,5231 ± 0,0341 | 0,4291 ± 0,0376 |

Random Forest có F1 macro trung bình cao nhất trong thí nghiệm. SVM có cùng Accuracy trung bình khi làm tròn đến bốn chữ số, nhưng F1 macro thấp hơn. Độ lệch chuẩn (ĐLC) mô tả dao động qua 5 fold. [Bảng từng fold](ket_qua/ket_qua_tung_fold.csv) và [ma trận ngoài fold của cả năm mô hình](ket_qua/ma_tran_nham_lan_cv.csv) có trong gói.

## 4. Đánh giá và phân tích lỗi

Random Forest dự đoán đúng **89/163 mẫu** trên tập giữ riêng, đạt **Accuracy 54,60%** và **F1 macro 0,4819**. Mốc so sánh luôn dự đoán lớp đông nhất trong tập huấn luyện đạt Accuracy 31,29% và F1 macro 0,1192.

| Nhãn thực tế ↓ / Dự đoán → | Giỏi | Khá | Trung bình | Yếu | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Giỏi | **34** | 8 | 6 | 3 | 66,67% |
| Khá | 9 | **10** | 5 | 11 | 28,57% |
| Trung bình | 5 | 6 | **6** | 12 | 20,69% |
| Yếu | 1 | 4 | 4 | **39** | 81,25% |

[Ảnh ma trận nhầm lẫn](ket_qua/ma_tran_nham_lan.png) · [Precision, Recall, F1 theo lớp](ket_qua/chi_so_tung_lop.csv)

- **Trung bình** bị sai nhiều nhất theo tỉ lệ, 23/29 mẫu (79,31%). Chiều nhầm phổ biến nhất trong ma trận là **Trung bình → Yếu** với 12 mẫu, tiếp theo là **Khá → Yếu** với 11 mẫu.
- **Khá** có 25/35 mẫu bị sai. Điểm bài tập của hai nhóm giữa có khoảng tứ phân vị chồng lấn trên bộ 813 mẫu. Khoảng này là 8,35–9,30 ở nhóm Khá và 7,70–9,10 ở nhóm Trung bình. Một điểm bài tập giống nhau có thể xuất hiện ở cả hai nhóm.

### Đặc trưng ảnh hưởng đến dự đoán

Xáo trộn từng đặc trưng 30 lần trên tập kiểm tra và đo mức giảm F1 macro của Random Forest.

| Đặc trưng | Mức giảm F1 macro trung bình | ĐLC |
| --- | ---: | ---: |
| Điểm bài tập | **0,1491** | 0,0279 |
| Điểm kiểm tra | **0,0692** | 0,0320 |
| Tổng lượt tương tác LMS | 0,0009 | 0,0158 |
| Chuyên cần trực tuyến | −0,0071 | 0,0187 |

Mô hình dựa nhiều nhất vào điểm bài tập, tiếp theo là điểm kiểm tra. Điểm chuyên cần và lượt tương tác có tương quan Spearman khoảng 0,84 trên dữ liệu đã xử lý vì cả hai được tính từ nhật ký LMS. Hai đặc trưng có thể mang thông tin trùng lặp. Các mức thay đổi rất nhỏ của hai biến LMS so với độ lệch chuẩn cho thấy phép thử này cung cấp ít bằng chứng về đóng góp riêng của chúng.

### Phạm vi diễn giải

Kết quả đo khả năng dự báo nhóm điểm thi của một học phần từ một kỳ học. Việc yêu cầu có đủ bốn bài quá trình và điểm thi làm mẫu nghiêng về sinh viên còn tham gia học. Cửa sổ dữ liệu dựa trên ngày nộp, vì OULAD không cung cấp thời điểm công bố điểm. Chỉ báo chuyên cần đo sự hiện diện trên LMS và cần được diễn giải trong bối cảnh học trực tuyến. Để dùng mô hình ở học phần hoặc trường khác, cần đánh giá trên dữ liệu của đơn vị đó.

## Tài liệu tham khảo

1. Kuzilek, J., Hlosta, M. và Zdrahal, Z. (2015). *Open University Learning Analytics dataset*. Dữ liệu gốc và bản dẫn xuất trong gói được ghi nguồn theo giấy phép CC BY 4.0. [UCI Machine Learning Repository](https://doi.org/10.24432/C5KK69) · [Giấy phép](https://creativecommons.org/licenses/by/4.0/)
2. Kuzilek, J., Hlosta, M. và Zdrahal, Z. (2017). *Open University Learning Analytics dataset*. Scientific Data, 4, 170171. [Bài mô tả dữ liệu](https://doi.org/10.1038/sdata.2017.171)
3. Scikit-learn. Tài liệu các thuật toán có giám sát và kiểm định phân tầng. [User Guide](https://scikit-learn.org/stable/supervised_learning.html) · [StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)
4. Scikit-learn. Tài liệu về chỉ số phân loại và độ quan trọng hoán vị. [Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) · [Permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
