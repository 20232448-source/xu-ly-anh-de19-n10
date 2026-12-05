import argparse
import csv
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

# ----------------------------------------------------------------------------
# CÁC THAM SỐ MẶC ĐỊNH (có thể chỉnh để khảo sát)
# ----------------------------------------------------------------------------
GAUSS_KSIZE = 5          # Kích thước kernel Gaussian (số lẻ)
GAUSS_SIGMA = 1.4        # Độ lệch chuẩn của Gaussian
SOBEL_KSIZE = 3          # Kích thước kernel Sobel
LAPLACIAN_KSIZE = 3      # Kích thước kernel Laplacian
DEFAULT_THRESHOLD = 50   # Ngưỡng T mặc định (thang 0-255)
# DANH SÁCH ẢNH ĐẦU VÀO (sửa ở đây rồi bấm Run, không cần gõ lệnh hay đổi tên ảnh):
#   - Ghi tên các tệp ảnh (hoặc đường dẫn đầy đủ), hoặc tên một thư mục chứa ảnh.
#   - 1 ảnh -> phân tích chi tiết; từ 2 ảnh trở lên -> so sánh thông số từng ảnh.
#   - Để trống [] -> tự tìm các ảnh tên bắt đầu bằng "input" cạnh file này.
#   Ví dụ: DANH_SACH_ANH = ["thieu_sang_1.jpg", "thieu_sang_2.jpg", "thieu_sang_3.jpg"]
DANH_SACH_ANH = ["N2.1.jpg", "N2.2.jpg", "N2.3.jpg", "N2.4.jpg", "N2.5.jpg", "N2.6.jpg", "N2.7.jpg", "N2.8.jpg", "N2.9.jpg", "N2.10.jpg"]
ANH_THANH_TRUOT = []
TOI_DA_ANH_THANH_TRUOT = 4
CANH_DAI_TOI_DA = 800    # Ảnh lớn hơn sẽ được thu nhỏ (cạnh dài tối đa, điểm ảnh) để các ảnh so sánh công bằng; 0 = không thu nhỏ
SURVEY_THRESHOLDS = [20, 40, 60, 80, 100, 140]   # Dãy ngưỡng dùng để khảo sát
MIN_NOISE_AREA = 10      # Thành phần biên có < 10 điểm ảnh coi là "nhiễu" (đốm lẻ)
MIN_LONG_AREA = 30       # Thành phần biên có >= 30 điểm ảnh coi là "đường biên liên tục"


# ----------------------------------------------------------------------------
# BƯỚC 0: ĐỌC ẢNH (hoặc tạo ảnh mẫu nếu không có file)
# ----------------------------------------------------------------------------
def tao_anh_mau():
    """Tạo ảnh mẫu tổng hợp (hình học + nhiễu) để chạy được ngay khi chưa có ảnh."""
    anh = np.full((400, 600, 3), 200, dtype=np.uint8)            # nền xám sáng
    cv2.rectangle(anh, (50, 60), (250, 220), (40, 90, 200), -1)  # hình chữ nhật
    cv2.circle(anh, (420, 140), 90, (30, 160, 60), -1)           # hình tròn
    cv2.ellipse(anh, (200, 320), (120, 50), 20, 0, 360, (180, 60, 60), -1)
    cv2.line(anh, (330, 280), (570, 380), (20, 20, 20), 4)       # đoạn thẳng
    cv2.putText(anh, "XLA", (390, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    # Thêm nhiễu Gaussian để thấy rõ tác dụng của bước lọc
    rng = np.random.default_rng(0)
    nhieu = rng.normal(0, 12, anh.shape)
    return np.clip(anh.astype(np.float64) + nhieu, 0, 255).astype(np.uint8)


def doc_tep_anh(duong_dan):
    """
    Đọc ảnh màu từ tệp, chịu được đường dẫn/tên tệp có dấu tiếng Việt trên Windows
    (cv2.imread thường lỗi với đường dẫn có dấu nên đọc byte bằng NumPy rồi giải mã).
    Trả về None nếu không đọc được.
    """
    try:
        du_lieu = np.fromfile(duong_dan, dtype=np.uint8)
        return cv2.imdecode(du_lieu, cv2.IMREAD_COLOR)    # OpenCV đọc ảnh theo thứ tự BGR
    except OSError:
        return None


def thu_nho_anh(anh, ten=""):
    """Thu nhỏ ảnh để cạnh dài không quá CANH_DAI_TOI_DA (giữ nguyên tỉ lệ), giúp các ảnh khác cỡ so sánh công bằng."""
    cao, rong = anh.shape[:2]
    if CANH_DAI_TOI_DA and max(cao, rong) > CANH_DAI_TOI_DA:
        tl = CANH_DAI_TOI_DA / max(cao, rong)
        print(f"[INFO] Thu nhỏ ảnh {ten}: {rong}x{cao} -> {int(rong * tl)}x{int(cao * tl)}")
        anh = cv2.resize(anh, (int(rong * tl), int(cao * tl)), interpolation=cv2.INTER_AREA)
    return anh


def doc_anh(duong_dan):
    """Đọc ảnh màu từ file. Nếu không tìm thấy thì dùng ảnh mẫu."""
    if duong_dan and os.path.exists(duong_dan):
        anh = doc_tep_anh(duong_dan)
        if anh is not None:
            print(f"[INFO] Đã đọc ảnh: {duong_dan}  (kích thước {anh.shape[1]}x{anh.shape[0]})")
            return thu_nho_anh(anh, os.path.basename(duong_dan))
    print("[INFO] Không tìm thấy ảnh đầu vào -> dùng ảnh mẫu tổng hợp.")
    return tao_anh_mau()


# ----------------------------------------------------------------------------
# BƯỚC 1: TIỀN XỬ LÝ
# ----------------------------------------------------------------------------
def tien_xu_ly(anh_bgr):
    """Chuyển ảnh xám và lọc Gaussian. Trả về (ảnh xám, ảnh xám đã lọc)."""
    # Chuyển BGR -> Grayscale: Y = 0.299R + 0.587G + 0.114B
    xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY)
    # Lọc Gaussian làm mịn ảnh, giảm nhiễu trước khi tính đạo hàm
    # (đạo hàm rất nhạy với nhiễu nên bắt buộc phải làm mịn trước)
    xam_loc = cv2.GaussianBlur(xam, (GAUSS_KSIZE, GAUSS_KSIZE), GAUSS_SIGMA)
    return xam, xam_loc


# ----------------------------------------------------------------------------
# BƯỚC 2: PHÁT HIỆN BIÊN
# ----------------------------------------------------------------------------
def chuan_hoa_uint8(anh_float):
    """Đưa ảnh số thực về thang 0-255 (uint8) để hiển thị và phân ngưỡng cùng thang."""
    return cv2.normalize(anh_float, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def bien_sobel(xam_loc):
    """
    Sobel: đạo hàm bậc 1 theo X và Y, độ lớn gradient G = sqrt(Gx^2 + Gy^2).
    Dùng kiểu CV_64F để không mất giá trị âm của đạo hàm.
    """
    gx = cv2.Sobel(xam_loc, cv2.CV_64F, 1, 0, ksize=SOBEL_KSIZE)   # đạo hàm theo X (biên dọc)
    gy = cv2.Sobel(xam_loc, cv2.CV_64F, 0, 1, ksize=SOBEL_KSIZE)   # đạo hàm theo Y (biên ngang)
    do_lon = cv2.magnitude(gx, gy)                                 # sqrt(gx^2 + gy^2)
    return gx, gy, chuan_hoa_uint8(do_lon)


def bien_laplacian(xam_loc):
    """
    Laplacian: đạo hàm bậc 2  ∇²f = ∂²f/∂x² + ∂²f/∂y².
    Biên nằm ở vị trí đạo hàm bậc 2 đổi dấu (zero-crossing); ở đây lấy trị tuyệt đối
    để hiển thị và phân ngưỡng độ mạnh của biên.
    """
    lap = cv2.Laplacian(xam_loc, cv2.CV_64F, ksize=LAPLACIAN_KSIZE)
    return chuan_hoa_uint8(np.abs(lap))


# ----------------------------------------------------------------------------
# BƯỚC 3: PHÂN NGƯỠNG
# ----------------------------------------------------------------------------
def phan_nguong(anh_bien, threshold_value):
    """Phân ngưỡng nhị phân: điểm ảnh > T -> 255 (biên), ngược lại -> 0 (nền)."""
    _, nhi_phan = cv2.threshold(anh_bien, threshold_value, 255, cv2.THRESH_BINARY)
    return nhi_phan


# ----------------------------------------------------------------------------
# BƯỚC 4: ĐÁNH GIÁ ĐỊNH LƯỢNG ĐƯỜNG BIÊN
# ----------------------------------------------------------------------------
def danh_gia_bien(nhi_phan):
    """
    Tính các chỉ số so sánh đường biên:
      - so_diem_bien   : tổng số điểm ảnh biên (đo "số lượng").
      - so_thanh_phan  : SỐ LƯỢNG ĐƯỜNG BIÊN = số thành phần liên thông 8-láng giềng
                         (mỗi đoạn biên rời nhau tính là 1 đường; càng nhiều = càng đứt đoạn).
      - do_dai_tb      : số điểm biên trung bình mỗi thành phần.
      - do_lien_tuc    : tỉ lệ điểm biên thuộc các đoạn dài (>= MIN_LONG_AREA) (đo "độ liên tục").
      - muc_nhieu      : tỉ lệ thành phần nhỏ (< MIN_NOISE_AREA) trên tổng số thành phần
                         (đo "mức nhiễu": các đốm biên lẻ tẻ do nhiễu).
    """
    so_diem_bien = int(np.count_nonzero(nhi_phan))
    n_nhan, _, thong_ke, _ = cv2.connectedComponentsWithStats(nhi_phan, connectivity=8)
    dien_tich = thong_ke[1:, cv2.CC_STAT_AREA]      # bỏ nhãn 0 (nền)
    so_thanh_phan = len(dien_tich)

    if so_thanh_phan == 0:
        return dict(so_diem_bien=0, so_thanh_phan=0, do_dai_tb=0.0,
                    do_lien_tuc=0.0, muc_nhieu=0.0)

    return dict(
        so_diem_bien=so_diem_bien,
        so_thanh_phan=so_thanh_phan,
        do_dai_tb=float(dien_tich.mean()),
        do_lien_tuc=float(dien_tich[dien_tich >= MIN_LONG_AREA].sum() / so_diem_bien),
        muc_nhieu=float(np.sum(dien_tich < MIN_NOISE_AREA) / so_thanh_phan),
    )


def in_bang_so_sanh(sobel_bin, lap_bin, T):
    """In bảng so sánh Sobel và Laplacian tại ngưỡng T (có thể chép vào báo cáo)."""
    a, b = danh_gia_bien(sobel_bin), danh_gia_bien(lap_bin)
    print(f"\n===== SO SÁNH ĐƯỜNG BIÊN TẠI NGƯỠNG T = {T} =====")
    print(f"{'Chỉ số':<40}{'Sobel':>12}{'Laplacian':>12}")
    print("-" * 64)
    print(f"{'Số điểm ảnh biên':<40}{a['so_diem_bien']:>12d}{b['so_diem_bien']:>12d}")
    print(f"{'Số lượng đường biên (đoạn liên thông)':<40}{a['so_thanh_phan']:>12d}{b['so_thanh_phan']:>12d}")
    print(f"{'Độ dài trung bình / thành phần':<40}{a['do_dai_tb']:>12.2f}{b['do_dai_tb']:>12.2f}")
    print(f"{'Độ liên tục (tỉ lệ đoạn dài)':<40}{a['do_lien_tuc']:>12.3f}{b['do_lien_tuc']:>12.3f}")
    print(f"{'Mức nhiễu (tỉ lệ đốm nhỏ)':<40}{a['muc_nhieu']:>12.3f}{b['muc_nhieu']:>12.3f}")


# ----------------------------------------------------------------------------
# BƯỚC 5: TRỰC QUAN HÓA
# ----------------------------------------------------------------------------
def ve_so_sanh_chinh(xam, xam_loc, sobel_raw, sobel_bin, lap_raw, lap_bin, T, thu_muc):
    """Cửa sổ chính: so sánh Sobel và Laplacian (trước và sau khi phân ngưỡng)."""
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f"So sánh phát hiện biên Sobel và Laplacian (ngưỡng T = {T})",
                 fontsize=15, fontweight="bold")

    cac_anh = [
        (xam,       "Ảnh xám gốc (chưa lọc)"),
        (xam_loc,   f"Ảnh xám sau lọc Gaussian ({GAUSS_KSIZE}x{GAUSS_KSIZE}, σ={GAUSS_SIGMA})"),
        (sobel_raw, "Biên Sobel (độ lớn gradient, chưa threshold)"),
        (sobel_bin, f"Biên Sobel sau threshold (T={T})"),
        (lap_raw,   "Biên Laplacian (|∇²f|, chưa threshold)"),
        (lap_bin,   f"Biên Laplacian sau threshold (T={T})"),
    ]
    # Sắp xếp: hàng 1 = gốc, lọc, Sobel thô; hàng 2 = Sobel nhị phân, Laplacian thô, Laplacian nhị phân
    for truc, (anh, tieu_de) in zip(ax.ravel(), cac_anh):
        truc.imshow(anh, cmap="gray", vmin=0, vmax=255)
        truc.set_title(tieu_de, fontsize=10)
        truc.grid(True, color="red", alpha=0.25, linewidth=0.5)   # bật lưới để dễ quan sát
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(thu_muc, "1_so_sanh_chinh.png"), dpi=150)
    return fig


def ve_khao_sat_nguong(sobel_raw, lap_raw, dai_nguong, thu_muc):
    """Khảo sát ảnh hưởng của ngưỡng: vẽ biên Sobel/Laplacian ứng với nhiều giá trị T."""
    n = len(dai_nguong)
    fig, ax = plt.subplots(2, n, figsize=(3.2 * n, 7))
    fig.suptitle("Khảo sát ảnh hưởng của tham số ngưỡng T", fontsize=15, fontweight="bold")
    for j, T in enumerate(dai_nguong):
        ax[0, j].imshow(phan_nguong(sobel_raw, T), cmap="gray")
        ax[0, j].set_title(f"Sobel, T = {T}", fontsize=10)
        ax[1, j].imshow(phan_nguong(lap_raw, T), cmap="gray")
        ax[1, j].set_title(f"Laplacian, T = {T}", fontsize=10)
        for i in range(2):
            ax[i, j].grid(True, color="red", alpha=0.25, linewidth=0.5)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(thu_muc, "2_khao_sat_nguong.png"), dpi=150)
    return fig


def ve_do_thi_chi_so(sobel_raw, lap_raw, thu_muc):
    """Vẽ đồ thị các chỉ số định lượng theo ngưỡng T (so sánh số lượng, liên tục, nhiễu)."""
    dai_T = list(range(5, 201, 5))
    kq_s = [danh_gia_bien(phan_nguong(sobel_raw, T)) for T in dai_T]
    kq_l = [danh_gia_bien(phan_nguong(lap_raw, T)) for T in dai_T]

    cac_chi_so = [
        ("so_diem_bien",  "Số điểm ảnh biên"),
        ("so_thanh_phan", "Số lượng đường biên (đoạn liên thông)"),
        ("do_lien_tuc",   "Độ liên tục (tỉ lệ đoạn dài)"),
        ("muc_nhieu",     "Mức nhiễu (tỉ lệ đốm nhỏ)"),
    ]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Chỉ số đường biên theo ngưỡng T: Sobel và Laplacian",
                 fontsize=15, fontweight="bold")
    for truc, (khoa, ten) in zip(ax.ravel(), cac_chi_so):
        truc.plot(dai_T, [r[khoa] for r in kq_s], "o-", label="Sobel", markersize=3)
        truc.plot(dai_T, [r[khoa] for r in kq_l], "s-", label="Laplacian", markersize=3)
        truc.set_title(ten, fontsize=11)
        truc.set_xlabel("Ngưỡng T")
        truc.grid(True, alpha=0.4)
        truc.legend()
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(thu_muc, "3_do_thi_chi_so.png"), dpi=150)
    return fig


def ve_slider_tuong_tac(xam_loc, sobel_raw, lap_raw, T0):
    """Cửa sổ tương tác: kéo thanh trượt để thay đổi ngưỡng T và xem biên thay đổi trực tiếp."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 6))
    plt.subplots_adjust(bottom=0.2)
    fig.suptitle("Điều chỉnh ngưỡng T bằng thanh trượt", fontsize=14, fontweight="bold")

    ax[0].imshow(xam_loc, cmap="gray")
    ax[0].set_title("Ảnh xám đã lọc Gaussian")
    h_s = ax[1].imshow(phan_nguong(sobel_raw, T0), cmap="gray", vmin=0, vmax=255)
    ax[1].set_title(f"Sobel sau threshold (T={T0})")
    h_l = ax[2].imshow(phan_nguong(lap_raw, T0), cmap="gray", vmin=0, vmax=255)
    ax[2].set_title(f"Laplacian sau threshold (T={T0})")
    for truc in ax:
        truc.grid(True, color="red", alpha=0.25, linewidth=0.5)

    truc_slider = plt.axes([0.2, 0.06, 0.6, 0.04])
    slider = Slider(truc_slider, "Ngưỡng T", 0, 255, valinit=T0, valstep=1)

    def cap_nhat(_):
        T = int(slider.val)
        h_s.set_data(phan_nguong(sobel_raw, T))
        h_l.set_data(phan_nguong(lap_raw, T))
        ax[1].set_title(f"Sobel sau threshold (T={T})")
        ax[2].set_title(f"Laplacian sau threshold (T={T})")
        fig.canvas.draw_idle()

    slider.on_changed(cap_nhat)
    fig._slider = slider      # giữ tham chiếu để slider không bị thu hồi bộ nhớ
    return fig


# ----------------------------------------------------------------------------
# BƯỚC 6: SO SÁNH NHIỀU ẢNH KHÁC NHAU NHƯNG CÙNG TÍNH CHẤT
# ----------------------------------------------------------------------------
DUOI_ANH = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CAC_CHI_SO = [
    ("so_diem_bien",  "Số điểm ảnh biên"),
    ("so_thanh_phan", "Số lượng đường biên"),
    ("do_lien_tuc",   "Độ liên tục"),
    ("muc_nhieu",     "Mức nhiễu"),
]
CAC_TOAN_TU = (("Sobel", "sobel"), ("Laplacian", "lap"))


def liet_ke_anh(thu_muc):
    """Liệt kê các tệp ảnh trong một thư mục."""
    return sorted(os.path.join(thu_muc, f) for f in os.listdir(thu_muc) if f.lower().endswith(DUOI_ANH))


def tim_anh_dau_vao():
    """Tìm các ảnh có tên bắt đầu bằng 'input' trong thư mục hiện tại (input.jpg, input2.jpg, input3.png, ...)."""
    return sorted(f for f in os.listdir(".") if f.lower().startswith("input") and f.lower().endswith(DUOI_ANH))


def lay_danh_sach_anh(tham_so):
    """
    Xác định danh sách ảnh đầu vào:
      1. có --input: một hoặc nhiều tệp ảnh, hoặc một thư mục chứa ảnh;
      2. không có --input nhưng DANH_SACH_ANH (đầu file) không rỗng: dùng danh sách đó;
      3. còn lại: tự tìm các ảnh tên bắt đầu bằng 'input' ở thư mục hiện tại.
    """
    ds = tham_so if tham_so else DANH_SACH_ANH
    if ds:
        if len(ds) == 1 and os.path.isdir(ds[0]):
            return liet_ke_anh(ds[0])
        return list(ds)
    return tim_anh_dau_vao()


def uoc_luong_nhieu(xam):
    """
    Ước lượng độ lệch chuẩn của nhiễu Gaussian trong ảnh xám (phương pháp Immerkaer, 1996):
    dùng một bộ lọc 3x3 triệt tiêu cấu trúc ảnh, phần dư còn lại chủ yếu là nhiễu.
    Đây là giá trị GẦN ĐÚNG, có thể cao hơn thực tế với ảnh nhiều chi tiết (biên cũng bị tính vào).
    """
    x = xam.astype(np.float64)
    cao, rong = x.shape
    if cao < 3 or rong < 3:
        return 0.0
    n = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    du = cv2.filter2D(x, -1, n)[1:-1, 1:-1]            # bỏ viền để tránh sai số mép
    return float(np.sqrt(np.pi / 2.0) * np.abs(du).sum() / (6.0 * (rong - 2) * (cao - 2)))


def phan_tich_anh(duong_dan):
    """Đọc một ảnh, tiền xử lý, tính đặc điểm ảnh và biên Sobel, Laplacian (chưa phân ngưỡng)."""
    anh = doc_tep_anh(duong_dan)
    if anh is None:
        raise SystemExit(f"Không đọc được ảnh: {duong_dan}")
    anh = thu_nho_anh(anh, os.path.basename(duong_dan))
    xam, xam_loc = tien_xu_ly(anh)
    _, _, sobel_raw = bien_sobel(xam_loc)
    return dict(ten=os.path.splitext(os.path.basename(duong_dan))[0], xam_loc=xam_loc,
                sobel=sobel_raw, lap=bien_laplacian(xam_loc),
                kich_thuoc=f"{xam.shape[1]}x{xam.shape[0]}", do_sang=float(xam.mean()),
                tuong_phan=float(xam.std()), nhieu=uoc_luong_nhieu(xam))


def in_bang_dac_diem_anh(cac_anh, thu_muc):
    """
    In đặc điểm của từng ảnh (kích thước, độ sáng trung bình, độ tương phản, ước lượng nhiễu) để kiểm tra các ảnh
    có thật sự cùng tính chất không và để giải thích sự khác nhau giữa các ảnh. Đồng thời lưu ra CSV.
    """
    rong = max(10, max(len(a["ten"]) for a in cac_anh) + 1)
    print("\n===== ĐẶC ĐIỂM CÁC ẢNH (sau khi thu nhỏ nếu cần) =====")
    print(f"{'Ảnh':<{rong}}{'Kích thước':>12}{'Độ sáng TB':>12}{'Tương phản':>12}{'Nhiễu ước lượng':>17}")
    print("-" * (rong + 53))
    for a in cac_anh:
        print(f"{a['ten']:<{rong}}{a['kich_thuoc']:>12}{a['do_sang']:>12.1f}{a['tuong_phan']:>12.1f}{a['nhieu']:>17.1f}")
    print("(Độ sáng TB và tương phản: thang 0-255; nhiễu ước lượng là độ lệch chuẩn gần đúng của nhiễu. "
          "Các ảnh cùng tính chất thì các giá trị này nên gần nhau.)")
    duong_dan = os.path.join(thu_muc, "dac_diem_anh.csv")
    with open(duong_dan, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["anh", "kich_thuoc", "do_sang_tb", "tuong_phan", "nhieu_uoc_luong"])
        for a in cac_anh:
            w.writerow([a["ten"], a["kich_thuoc"], round(a["do_sang"], 2), round(a["tuong_phan"], 2), round(a["nhieu"], 2)])
    return duong_dan


def in_bang_khao_sat(sobel_raw, lap_raw, dai_nguong, thu_muc):
    """Chế độ một ảnh: in bảng chỉ số ở TẤT CẢ các ngưỡng khảo sát (cả hai toán tử) và lưu ra CSV."""
    print("\n===== KHẢO SÁT NGƯỠNG T (một ảnh) =====")
    print(f"{'T':>4} | {'Sobel':^37} | {'Laplacian':^37}")
    print(f"{'':>4} | {'Điểm biên':>9}{'Số đường':>9}{'Liên tục':>10}{'Nhiễu':>9} | {'Điểm biên':>9}{'Số đường':>9}{'Liên tục':>10}{'Nhiễu':>9}")
    print("-" * 90)
    dong = []
    for T in dai_nguong:
        ms = danh_gia_bien(phan_nguong(sobel_raw, T)); ml = danh_gia_bien(phan_nguong(lap_raw, T))
        print(f"{T:>4} | {ms['so_diem_bien']:>9d}{ms['so_thanh_phan']:>9d}{ms['do_lien_tuc']:>10.3f}{ms['muc_nhieu']:>9.3f} | "
              f"{ml['so_diem_bien']:>9d}{ml['so_thanh_phan']:>9d}{ml['do_lien_tuc']:>10.3f}{ml['muc_nhieu']:>9.3f}")
        for tt, m in (("Sobel", ms), ("Laplacian", ml)):
            dong.append([T, tt, m["so_diem_bien"], m["so_thanh_phan"], round(m["do_dai_tb"], 2),
                         round(m["do_lien_tuc"], 4), round(m["muc_nhieu"], 4)])
    duong_dan = os.path.join(thu_muc, "khao_sat_nguong.csv")
    with open(duong_dan, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["T", "toan_tu", "so_diem_bien", "so_luong_duong_bien", "do_dai_tb", "do_lien_tuc", "muc_nhieu"])
        w.writerows(dong)
    return duong_dan


def tinh_chi_so_nhieu_anh(cac_anh, dai_nguong):
    """Tính các chỉ số đường biên của TỪNG ảnh, với cả hai toán tử, ở từng ngưỡng. Khoá: (tên ảnh, toán tử, T)."""
    kq = {}
    for anh in cac_anh:
        for ten_tt, khoa in CAC_TOAN_TU:
            for T in dai_nguong:
                kq[(anh["ten"], ten_tt, T)] = danh_gia_bien(phan_nguong(anh[khoa], T))
    return kq


def in_bang_nhieu_anh(kq, cac_anh, dai_nguong):
    """
    In bảng thông số của từng ảnh (mỗi ảnh một dòng) cho từng toán tử và từng ngưỡng để so sánh trực tiếp.
    Dấu * đánh dấu ảnh tốt nhất ở cột đó (độ liên tục cao nhất, mức nhiễu thấp nhất, độ dài trung bình lớn nhất);
    chỉ để tham khảo, người xem tự đánh giá dựa trên các số liệu.
    Ảnh không có điểm biên nào (ngưỡng quá cao hoặc ảnh phẳng) không được xét khi đánh dấu, tính trung bình
    và tóm tắt, vì các chỉ số của ảnh trống (độ liên tục 0, mức nhiễu 0) không phản ánh chất lượng biên.
    """
    rong = max(10, max(len(a["ten"]) for a in cac_anh) + 1)
    for T in dai_nguong:
        for ten_tt, _ in CAC_TOAN_TU:
            print(f"\n===== {ten_tt.upper()} - NGƯỠNG T = {T} - {len(cac_anh)} ảnh =====")
            print(f"{'Ảnh':<{rong}}{'Điểm biên':>11}{'Số đường biên':>15}{'ĐD TB':>10}{'Liên tục':>11}{'Mức nhiễu':>11}")
            print("-" * (rong + 58))
            ms = {a["ten"]: kq[(a["ten"], ten_tt, T)] for a in cac_anh}
            co = {t: m for t, m in ms.items() if m["so_diem_bien"] > 0}      # chỉ các ảnh có biên
            if co:
                tot_lt = max(m["do_lien_tuc"] for m in co.values())
                lt_min = min(m["do_lien_tuc"] for m in co.values())
                tot_nh = min(m["muc_nhieu"] for m in co.values())
                nh_max = max(m["muc_nhieu"] for m in co.values())
                tot_dd = max(m["do_dai_tb"] for m in co.values())
            for a in cac_anh:
                m = ms[a["ten"]]
                if a["ten"] not in co:
                    print(f"{a['ten']:<{rong}}{m['so_diem_bien']:>11d}{m['so_thanh_phan']:>15d}{'-':>10}{'-':>11}{'-':>11}   (không có biên)")
                    continue
                lt = f"{m['do_lien_tuc']:.3f}" + ("*" if m["do_lien_tuc"] == tot_lt else " ")
                nh = f"{m['muc_nhieu']:.3f}" + ("*" if m["muc_nhieu"] == tot_nh else " ")
                dd = f"{m['do_dai_tb']:.1f}" + ("*" if m["do_dai_tb"] == tot_dd else " ")
                print(f"{a['ten']:<{rong}}{m['so_diem_bien']:>11d}{m['so_thanh_phan']:>15d}{dd:>10}{lt:>11}{nh:>11}")
            if not co:
                print("Không ảnh nào có điểm biên ở ngưỡng này.")
                continue
            # Dòng trung bình của các ảnh có biên (chỉ có ý nghĩa khi các ảnh cùng tính chất)
            tb = lambda k: sum(m[k] for m in co.values()) / len(co)
            print("-" * (rong + 58))
            print(f"{'TRUNG BÌNH':<{rong}}{tb('so_diem_bien'):>11.0f}{tb('so_thanh_phan'):>15.1f}{tb('do_dai_tb'):>10.1f}"
                  f"{tb('do_lien_tuc'):>11.3f}{tb('muc_nhieu'):>11.3f}   (trên {len(co)}/{len(ms)} ảnh có biên)")
            # Dòng tóm tắt theo từng tiêu chí (không gộp thành một ảnh "phù hợp nhất")
            def ten_anh(khoa, gia_tri):
                return ", ".join(t for t, m in co.items() if m[khoa] == gia_tri)
            print(f"Tóm tắt: liên tục cao nhất = {ten_anh('do_lien_tuc', tot_lt)} ({tot_lt:.3f}), thấp nhất = "
                  f"{ten_anh('do_lien_tuc', lt_min)} ({lt_min:.3f}); mức nhiễu thấp nhất = {ten_anh('muc_nhieu', tot_nh)} "
                  f"({tot_nh:.3f}), cao nhất = {ten_anh('muc_nhieu', nh_max)} ({nh_max:.3f})")
    print("\n(* = tốt nhất ở cột đó: độ liên tục cao nhất, mức nhiễu thấp nhất, độ dài trung bình lớn nhất; "
          "dòng TRUNG BÌNH chỉ có ý nghĩa khi các ảnh cùng tính chất)")


def luu_csv_nhieu_anh(kq, thu_muc):
    """Lưu toàn bộ thông số ra CSV (utf-8-sig để Excel đọc đúng tiếng Việt)."""
    duong_dan = os.path.join(thu_muc, "so_sanh_nhieu_anh.csv")
    with open(duong_dan, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["anh", "toan_tu", "T", "so_diem_bien", "so_luong_duong_bien", "do_dai_tb", "do_lien_tuc", "muc_nhieu"])
        for (ten, tt, T), m in kq.items():
            w.writerow([ten, tt, T, m["so_diem_bien"], m["so_thanh_phan"], round(m["do_dai_tb"], 2),
                        round(m["do_lien_tuc"], 4), round(m["muc_nhieu"], 4)])
    return duong_dan


def ve_nhieu_anh_cung_nguong(cac_anh, T, thu_muc):
    """Hình: mỗi ảnh một hàng gồm ảnh sau lọc, biên Sobel và biên Laplacian ở cùng ngưỡng T (kèm thông số)."""
    n = len(cac_anh)
    fig, ax = plt.subplots(n, 3, figsize=(14, 3.6 * n), squeeze=False)
    fig.suptitle(f"Biên Sobel và Laplacian của {n} ảnh tại ngưỡng T = {T}", fontsize=15, fontweight="bold")
    for i, anh in enumerate(cac_anh):
        ax[i, 0].imshow(anh["xam_loc"], cmap="gray", vmin=0, vmax=255)
        ax[i, 0].set_title(f"{anh['ten']} (sau lọc Gaussian)", fontsize=10)
        for j, (ten_tt, khoa) in enumerate(CAC_TOAN_TU, start=1):
            nhi_phan = phan_nguong(anh[khoa], T)
            m = danh_gia_bien(nhi_phan)
            ax[i, j].imshow(nhi_phan, cmap="gray", vmin=0, vmax=255)
            ax[i, j].set_title(f"{ten_tt}: {m['so_thanh_phan']} đường biên, liên tục {m['do_lien_tuc']:.2f}, "
                               f"nhiễu {m['muc_nhieu']:.2f}", fontsize=9)
    for truc in ax.ravel():
        truc.grid(True, color="red", alpha=0.25, linewidth=0.5)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(thu_muc, "4_cac_anh_cung_nguong.png"), dpi=130)
    return fig


def ve_nhieu_anh_theo_nguong(kq, cac_anh, dai_nguong, thu_muc):
    """Hình: hàng trên là Sobel, hàng dưới là Laplacian; mỗi cột một chỉ số; mỗi ảnh một đường theo ngưỡng T."""
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle("Chỉ số đường biên của các ảnh theo ngưỡng T (mỗi ảnh một đường)", fontsize=14, fontweight="bold")
    mau = plt.cm.tab10(np.arange(len(cac_anh)) % 10)
    for r, (ten_tt, _) in enumerate(CAC_TOAN_TU):
        for c, (khoa, ten) in enumerate(CAC_CHI_SO):
            truc = ax[r, c]
            for k, anh in enumerate(cac_anh):
                truc.plot(dai_nguong, [kq[(anh["ten"], ten_tt, T)][khoa] for T in dai_nguong],
                          "-o", color=mau[k], markersize=3.5, label=anh["ten"])
            if khoa in ("so_diem_bien", "so_thanh_phan"):
                truc.set_yscale("symlog", linthresh=1)
                ten += " (thang log)"
            truc.set_title(f"{ten_tt}: {ten}", fontsize=10)
            truc.set_xlabel("Ngưỡng T")
            truc.grid(True, alpha=0.4)
    ax[0, 0].legend(fontsize=7)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(thu_muc, "5_cac_anh_theo_nguong.png"), dpi=130)
    return fig


def chon_anh_thanh_truot(cac_anh, ten_chon):
    """Chọn các ảnh đưa lên thanh trượt (theo tên do người dùng ghi, tối đa TOI_DA_ANH_THANH_TRUOT ảnh)."""
    if ten_chon:
        co_san = {a["ten"] for a in cac_anh}
        for t in ten_chon:
            if t not in co_san:
                print(f"[CẢNH BÁO] Không có ảnh tên '{t}' để đưa lên thanh trượt (tên có sẵn: {', '.join(sorted(co_san))})")
        chon = [a for a in cac_anh if a["ten"] in ten_chon]
    else:
        chon = list(cac_anh)
    if not chon:
        chon = list(cac_anh)
    if len(chon) > TOI_DA_ANH_THANH_TRUOT:
        print(f"[INFO] Thanh trượt chỉ hiển thị tối đa {TOI_DA_ANH_THANH_TRUOT} ảnh: "
              + ", ".join(a["ten"] for a in chon[:TOI_DA_ANH_THANH_TRUOT]))
        chon = chon[:TOI_DA_ANH_THANH_TRUOT]
    return chon


def ve_nhieu_anh_slider(cac_anh, T0):
    """
    Cửa sổ tương tác cho nhiều ảnh: mỗi ảnh một hàng (ảnh sau lọc, biên Sobel, biên Laplacian);
    kéo thanh trượt thì biên của TẤT CẢ các ảnh đổi cùng lúc, tiêu đề hiện số đường biên, độ liên tục, mức nhiễu.
    """
    n = len(cac_anh)
    fig, ax = plt.subplots(n, 3, figsize=(13, 2.9 * n + 1.2), squeeze=False)
    fig.suptitle("Thanh trượt chỉnh ngưỡng T cho nhiều ảnh (các ảnh đổi cùng lúc)", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.93, bottom=0.11, hspace=0.35, left=0.05, right=0.98)
    hinh = {}
    def tieu_de(ten_tt, m):
        return f"{ten_tt}: {m['so_thanh_phan']} đường biên, liên tục {m['do_lien_tuc']:.2f}, nhiễu {m['muc_nhieu']:.2f}"
    for i, anh in enumerate(cac_anh):
        ax[i, 0].imshow(anh["xam_loc"], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax[i, 0].set_title(f"{anh['ten']} (sau lọc Gaussian)", fontsize=9)
        for j, (ten_tt, khoa) in enumerate(CAC_TOAN_TU, start=1):
            nhi_phan = phan_nguong(anh[khoa], T0)
            hinh[(i, j)] = ax[i, j].imshow(nhi_phan, cmap="gray", vmin=0, vmax=255, interpolation="nearest")   # nearest: vẽ nhanh hơn, đỡ giật
            ax[i, j].set_title(tieu_de(ten_tt, danh_gia_bien(nhi_phan)), fontsize=8)
    for truc in ax.ravel():
        truc.grid(True, color="red", alpha=0.25, linewidth=0.5)
    slider = Slider(plt.axes([0.2, 0.03, 0.6, 0.03]), "Ngưỡng T", 0, 255, valinit=T0, valstep=1)

    def cap_nhat(_):
        T = int(slider.val)
        for i, anh in enumerate(cac_anh):
            for j, (ten_tt, khoa) in enumerate(CAC_TOAN_TU, start=1):
                nhi_phan = phan_nguong(anh[khoa], T)
                hinh[(i, j)].set_data(nhi_phan)
                ax[i, j].set_title(tieu_de(ten_tt, danh_gia_bien(nhi_phan)), fontsize=8)
        fig.canvas.draw_idle()

    slider.on_changed(cap_nhat)
    fig._slider = slider            # giữ tham chiếu để thanh trượt không bị thu hồi bộ nhớ
    return fig


def trinh_chieu(cac_buoc, hien_thi, chon):
    """
    Hiển thị các hình LẦN LƯỢT, mỗi lúc chỉ một cửa sổ (đóng cửa sổ để sang hình tiếp theo)
    thay vì mở đồng thời nhiều cửa sổ. Tham số chon: danh sách số thứ tự hình cần xem (rỗng = xem hết).
    """
    for i, (ten, tao_hinh) in enumerate(cac_buoc, 1):
        fig = tao_hinh()                       # chỉ tạo hình khi tới lượt nó
        if hien_thi and (not chon or i in chon):
            print(f"[HIỂN THỊ] Hình {i}/{len(cac_buoc)}: {ten}  -> đóng cửa sổ để xem hình tiếp theo")
            plt.show()
        plt.close(fig)


# ----------------------------------------------------------------------------
# CHƯƠNG TRÌNH CHÍNH
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phát hiện biên bằng Sobel và Laplacian")
    parser.add_argument("--input", nargs="+", default=None,
                        help="Một ảnh, nhiều ảnh (cùng tính chất) hoặc một thư mục ảnh. "
                             "Mặc định: các ảnh tên bắt đầu bằng 'input' ở thư mục hiện tại")
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD,
                        help="Giá trị ngưỡng T (0-255)")
    parser.add_argument("--thresholds", type=int, nargs="+", default=SURVEY_THRESHOLDS,
                        help="Dãy ngưỡng dùng để khảo sát (ví dụ: 20 60 100 140)")
    parser.add_argument("--anh-truot", nargs="+", default=[],
                        help="Tên các ảnh (không đuôi) đưa lên thanh trượt ở chế độ nhiều ảnh (tối đa 4)")
    parser.add_argument("--hinh", type=int, nargs="+", default=[],
                        help="Chỉ hiển thị các hình có số thứ tự này (mặc định: lần lượt từng hình)")
    parser.add_argument("--output-dir", default="ket_qua", help="Thư mục lưu kết quả")
    parser.add_argument("--no-show", action="store_true", help="Không mở cửa sổ hiển thị")
    args = parser.parse_args()
    hien_thi = not args.no_show

    # Kiểm tra tham số ngưỡng: phải nằm trong 0-255 (ảnh biên đã chuẩn hoá về thang này)
    for t in [args.threshold] + list(args.thresholds):
        if not 0 <= t <= 255:
            raise SystemExit(f"Ngưỡng T phải nằm trong khoảng 0 đến 255 (nhận được {t}).")
    args.thresholds = sorted(set(args.thresholds))

    os.makedirs(args.output_dir, exist_ok=True)

    danh_sach_anh = lay_danh_sach_anh(args.input)    # 0 ảnh: dùng ảnh mẫu; 1 ảnh: phân tích; từ 2 ảnh: so sánh
    for duong_dan in danh_sach_anh:                  # ảnh do người dùng chỉ định mà không tồn tại thì báo lỗi, không dùng ảnh mẫu
        if not os.path.isfile(duong_dan):
            raise SystemExit(f"Không tìm thấy ảnh: {duong_dan} (kiểm tra lại tên ảnh hoặc đường dẫn)")

    # ===== CHẾ ĐỘ 1: so sánh nhiều ảnh khác nhau nhưng cùng tính chất =====
    if len(danh_sach_anh) >= 2:
        cac_anh = [phan_tich_anh(p) for p in danh_sach_anh]
        da_co = {}
        for anh in cac_anh:                          # tránh trùng tên ảnh
            da_co[anh["ten"]] = da_co.get(anh["ten"], 0) + 1
            if da_co[anh["ten"]] > 1:
                anh["ten"] += f"_{da_co[anh['ten']]}"
        print("[CHẾ ĐỘ] SO SÁNH NHIỀU ẢNH cùng tính chất")
        print(f"[INFO] So sánh {len(cac_anh)} ảnh: " + ", ".join(a["ten"] for a in cac_anh))
        in_bang_dac_diem_anh(cac_anh, args.output_dir)
        kq = tinh_chi_so_nhieu_anh(cac_anh, args.thresholds)
        in_bang_nhieu_anh(kq, cac_anh, args.thresholds)
        print(f"\n[INFO] Đã lưu số liệu: {luu_csv_nhieu_anh(kq, args.output_dir)} "
              f"và {os.path.join(args.output_dir, 'dac_diem_anh.csv')}")
        trinh_chieu([
            ("Các ảnh tại cùng ngưỡng T", lambda: ve_nhieu_anh_cung_nguong(cac_anh, args.threshold, args.output_dir)),
            ("Chỉ số của các ảnh theo ngưỡng T", lambda: ve_nhieu_anh_theo_nguong(kq, cac_anh, args.thresholds, args.output_dir)),
            ("Thanh trượt chỉnh ngưỡng T cho nhiều ảnh",
             lambda: ve_nhieu_anh_slider(chon_anh_thanh_truot(cac_anh, args.anh_truot or ANH_THANH_TRUOT), args.threshold)),
        ], hien_thi, args.hinh)
        return

    # ===== CHẾ ĐỘ 2: xử lý một ảnh =====
    print("[CHẾ ĐỘ] XỬ LÝ MỘT ẢNH. (Muốn so sánh nhiều ảnh cùng tính chất: đặt thêm các ảnh input2.jpg, "
          "input3.jpg,... cạnh file này, hoặc chạy với --input anh1 anh2 ...)")
    # 1. Đọc ảnh và tiền xử lý
    anh_bgr = doc_anh(danh_sach_anh[0] if danh_sach_anh else "input.jpg")
    xam, xam_loc = tien_xu_ly(anh_bgr)

    # 2. Phát hiện biên bằng Sobel và Laplacian trên ảnh đã lọc
    _, _, sobel_raw = bien_sobel(xam_loc)
    lap_raw = bien_laplacian(xam_loc)

    # 3. Phân ngưỡng với giá trị T do người dùng chọn
    T = args.threshold
    sobel_bin = phan_nguong(sobel_raw, T)
    lap_bin = phan_nguong(lap_raw, T)

    # 4. In bảng so sánh chi tiết ở ngưỡng T, rồi bảng khảo sát ở tất cả các ngưỡng
    in_bang_so_sanh(sobel_bin, lap_bin, T)
    duong_dan_csv = in_bang_khao_sat(sobel_raw, lap_raw, args.thresholds, args.output_dir)
    print(f"\n[INFO] Đã lưu bảng khảo sát ngưỡng: {duong_dan_csv}")

    # 5. Vẽ và hiển thị các hình LẦN LƯỢT (mỗi lúc một cửa sổ)
    thu_muc = args.output_dir
    trinh_chieu([
        ("So sánh chính Sobel và Laplacian",
         lambda: ve_so_sanh_chinh(xam, xam_loc, sobel_raw, sobel_bin, lap_raw, lap_bin, T, thu_muc)),
        ("Khảo sát ảnh hưởng của ngưỡng T",
         lambda: ve_khao_sat_nguong(sobel_raw, lap_raw, args.thresholds, thu_muc)),
        ("Đồ thị các chỉ số theo ngưỡng T",
         lambda: ve_do_thi_chi_so(sobel_raw, lap_raw, thu_muc)),
        ("Thanh trượt chỉnh ngưỡng T",
         lambda: ve_slider_tuong_tac(xam_loc, sobel_raw, lap_raw, T)),
    ], hien_thi, args.hinh)
    print(f"\n[INFO] Đã lưu các hình kết quả vào thư mục: {thu_muc}/")


if __name__ == "__main__":
    main()