# Tiền xử lý ảnh và phát hiện biên bằng Laplacian và Sobel

Bài tập lớn môn **Xử lý ảnh và Thị giác máy tính** - Đề tài 19 - Nhóm 10.
Giảng viên hướng dẫn: Đặng Khánh Trung.
Thành viên: Phạm Văn An, Vũ Đức Hạnh, Nguyễn Văn Học (nhóm trưởng).

## Chức năng

- Đọc ảnh, chuyển ảnh xám, lọc Gaussian để khử nhiễu.
- Phát hiện biên bằng **Sobel** (`cv2.Sobel`, `cv2.magnitude`) và **Laplacian** (`cv2.Laplacian`).
- Phân ngưỡng nhị phân với ngưỡng T điều chỉnh được (tham số dòng lệnh và thanh trượt).
- Khảo sát ngưỡng T: bảng số liệu, hình biên ở nhiều ngưỡng, đồ thị các chỉ số theo T.
- So sánh nhiều ảnh cùng tính chất: in thông số của từng ảnh (số điểm biên, **số lượng đường biên**, độ dài trung bình, độ liên tục, mức nhiễu), kèm đặc điểm ảnh (độ sáng, tương phản, nhiễu ước lượng).

## Cài đặt

```
pip install -r requirements.txt
```

## Cách dùng

Có ba cách đưa ảnh vào, chương trình tự chọn chế độ theo số ảnh:

1. **Đặt ảnh cạnh file code, tên bắt đầu bằng `input`** (`input.jpg`, `input2.jpg`, `input3.png`, ...) rồi chạy:
   ```
   python phat_hien_bien.py
   ```
2. **Chỉ định ảnh bằng tham số** (tên ảnh tự do, có thể có dấu tiếng Việt, hoặc một thư mục ảnh):
   ```
   python phat_hien_bien.py --input a.jpg b.jpg c.jpg --thresholds 20 60 100 140
   python phat_hien_bien.py --input thu_muc_anh
   ```
3. **Sửa danh sách `DANH_SACH_ANH` ở đầu file `phat_hien_bien.py`** rồi bấm Run (không cần gõ lệnh).

- 1 ảnh: phân tích chi tiết (hình so sánh, khảo sát ngưỡng, đồ thị, thanh trượt).
- Từ 2 ảnh: so sánh thông số từng ảnh ở từng ngưỡng. Nên đưa vào các ảnh **cùng tính chất** (ví dụ cùng thiếu sáng).
  Hình thứ 3 là **thanh trượt** chỉnh T cho nhiều ảnh cùng lúc, hiển thị tối đa 4 ảnh (vẽ lại nhiều ảnh mỗi lần kéo sẽ giật). Chọn ảnh bằng `--anh-truot N1.4 N1.3 N1.7` hoặc sửa `ANH_THANH_TRUOT` ở đầu file.
- Không có ảnh nào: dùng ảnh mẫu tổng hợp.

## Tham số dòng lệnh

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--input` | Một ảnh, nhiều ảnh hoặc một thư mục ảnh | tự tìm ảnh `input*` |
| `--threshold` | Ngưỡng T dùng để vẽ hình (0 đến 255) | 50 |
| `--thresholds` | Dãy ngưỡng khảo sát | 20 40 60 80 100 140 |
| `--anh-truot` | Tên các ảnh (không đuôi) đưa lên thanh trượt ở chế độ nhiều ảnh, tối đa 4 | 4 ảnh đầu |
| `--hinh` | Chỉ xem các hình có số thứ tự này | xem lần lượt từng hình |
| `--output-dir` | Thư mục lưu kết quả | `ket_qua` |
| `--no-show` | Không mở cửa sổ, chỉ lưu kết quả | tắt |

Các hình được hiển thị **lần lượt từng cửa sổ**; đóng cửa sổ này thì hình tiếp theo mới hiện.

## Kết quả đầu ra (thư mục `ket_qua`)

- Chế độ một ảnh: `1_so_sanh_chinh.png`, `2_khao_sat_nguong.png`, `3_do_thi_chi_so.png`, `khao_sat_nguong.csv`.
- Chế độ nhiều ảnh: `4_cac_anh_cung_nguong.png`, `5_cac_anh_theo_nguong.png`, `so_sanh_nhieu_anh.csv`, `dac_diem_anh.csv`.

## Các độ đo đường biên

Tính trên ảnh biên nhị phân, thành phần liên thông theo 8 láng giềng:

- **Số điểm biên:** tổng số điểm ảnh biên.
- **Số lượng đường biên:** số thành phần liên thông (số đoạn biên rời nhau).
- **Độ dài trung bình:** số điểm biên chia số đường biên.
- **Độ liên tục:** tỉ lệ điểm biên nằm trong các đoạn dài (từ 30 điểm ảnh).
- **Mức nhiễu:** tỉ lệ số đường biên nhỏ (dưới 10 điểm ảnh).

## Lưu ý

- Ngưỡng T là ngưỡng **tương đối**: ảnh biên được chuẩn hoá về 0 đến 255 theo giá trị lớn nhất của từng ảnh.
- `cv2.Laplacian` với `ksize = 3` dùng kernel `[2 0 2; 0 -8 0; 2 0 2]`, khác kernel cổ điển (`ksize = 1`).
- Ảnh có cạnh dài hơn 800 điểm ảnh được thu nhỏ để các ảnh so sánh công bằng (đổi bằng `CANH_DAI_TOI_DA`).
- Các độ đo là quy ước của đề tài, chưa so với ảnh biên chuẩn.