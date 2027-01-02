# Project: Xây dựng mạng CNN bypass captcha của web tra cứu kết quả tuyển sinh UET

## Motivation

[Trang web tra cứu kết quả tuyển sinh UET](https://tuyensinh.uet.vnu.edu.vn/category/tra-cuu/ket-qua-tuyen-sinh/) là một mỏ dữ liệu khổng lồ. Nếu biết được số CCCD của thí sinh, có thể tra được ra các thông tin về điểm số và phương thức xét tuyển của thí sinh:

- Điểm số của phương thức cao nhất.

- Danh sách các phương thức mà thí sinh đã sử dụng để xét tuyển (HSA, SAT, THPT, điểm quy đổi IELTS,...).

- Thí sinh có đăng kí nguyện vọng học UET trên cổng quản lý của Bộ GD&ĐT hay không (nhiều thí sinh dù có điểm số khá cao khi xét qua các phương thức tuyển sinh của UET, nhưng thực ra họ không đăng kí nguyện vọng học UET trên cổng quản lý của Bộ GD&ĐT).

Tuy nhiên để có thể khai thác được nguồn dữ liệu này thì chúng ta phải đối mặt với một cái captcha cổ điển, với yêu cầu là phải nhập được 5 chữ số xuất hiện trong ảnh captcha.

<div align="center">
  <img width="120" height="30" alt="preview" src="https://github.com/user-attachments/assets/879a7923-ccc5-46fb-80f1-4f94ed7126b7" />
</div>

Trên thực tế đây là bài toán có thể sử dụng mạng CNN để giải quyết với ý tưởng rất đơn giản: Cho model CNN đọc ảnh, yêu cầu đọc ra 5 chữ số trích xuất được từ ảnh captcha. Đó là động lực để Project này được xây dựng.

## Tổng quan luồng dữ liệu

<div align="center">
  <img width="2012" height="742" alt="Tổng quan hệ thống" src="https://github.com/user-attachments/assets/624e4556-0e44-4801-8f0e-9c1b569b2834" />
</div>

## Quy trình xây dựng mạng CNN

Để xây dựng được mạng học sâu, bao giờ chúng ta cũng phải có một số bước rất nhất định theo đúng quy trình:
- [Xác định đầu vào và đầu ra của mạng học sâu](#xác-định-đầu-vào-và-đầu-ra-của-mạng-học-sâu)
- [Thu thập nguồn dữ liệu](#thu-thập-nguồn-dữ-liệu)
- [Tiền xử lý dữ liệu](#tiền-xử-lý-dữ-liệu)
- [Gán nhãn dữ liệu](#gán-nhãn-dữ-liệu)
- [Chia tập dữ liệu thành 3 phần: train, val, test](#chia-tập-dữ-liệu-thành-3-phần-train-val-test)
- [Thiết kế kiến trúc mạng](#thiết-kế-kiến-trúc-mạng)
- [Train mạng](#train-mạng)
- [Đưa mạng vào sử dụng](#đưa-mạng-vào-sử-dụng)

### Xác định đầu vào và đầu ra của mạng học sâu

Ảnh captcha trên trang tra cứu kết quả tuyển sinh của UET là một ảnh có kích thước 120x30.

Ý tưởng ban đầu của chúng ta là đưa ảnh 120x30 vào mạng để máy nhận diện ra số trong hình ảnh.

Tuy nhiên cách làm này có một vấn đề là chúng ta có thể sẽ phải thiết kế lên đến... 10^5 lớp đầu ra. Bởi vì với 5 chữ số, mỗi chữ số có một cách chọn từ 0 đến 9. Thiết kế mạng học sâu như vậy sẽ cực kì phi lý.

Do đó ta phải tính đến phương án: Đưa ảnh chỉ gồm các chữ số được cắt ra từ ảnh ban đầu, đưa cho mạng học sâu tìm giá trị của số trong ảnh và ghép chúng lại thành đúng mã captcha cần điền.

- **Input:** 5 ảnh được cắt ra từ ảnh captcha ban đầu.
- **Output:** Mã captcha được lấy từ đúng thứ tự của 5 ảnh sau khi được model nhận diện.

### Thu thập nguồn dữ liệu

Trang web tra cứu có một cái endpoint rất hay (được mô tả trong `config.py`). Mỗi khi truy cập vào nó là ta sẽ nhận được một ảnh captcha 120x30 mới toanh. Dựa vào đó chúng ta có thể cào nó về và lưu trữ dạng dữ liệu ảnh png.

Việc thu thập này được tự động hóa bằng thư viện requests.

`crawl_raw_data.py` là một phiên bản thử nghiệm local trên máy để xem xét quá trình cào ảnh captcha thông qua endpoint này trông như thế nào. Ảnh mà bản thử nghiệm thu về được lưu tạm trong `preview.png`.

Để có thể thu thập dữ liệu tự động theo quy mô lớn (5000 ảnh captcha), chúng ta có thể đưa nó lên Google Colab bằng file `notebooks/Crawl_c_dataset.ipynb`. Mỗi khi cào xong số lượng dữ liệu cần thiết, ta sẽ được zip dataset lại và lưu trực tiếp vào Google Drive.

### Tiền xử lý dữ liệu

Qua việc phân tích vấn đề của ảnh đầu vào, ta xác định các ảnh 120x30 cần được cắt ra thành các ảnh 24x30 và đồng thời phải gán nhãn cho các ảnh. Ảnh là chữ số nào thì nằm ở folder có tên là chữ số ấy.

Vấn đề gặp phải khi dùng phương pháp cắt 24x30 thuần túy: Ảnh ở phần cắt No.1 bị mất một phần ở biên bên phải, ảnh ở phần cắt No.5 bị mất một phần ở biên bên trái. Lý do cho vấn đề này là các chữ số trong ảnh captcha gốc không phân bố theo đúng tọa độ (5*24)x30 mà có chút bị "díu dít" vào nhau về phía chính giữa ảnh 120x30 gốc.


<div align="center">
  <img width="1344" height="756" alt="captcha_no_offset_demo_1798790095174" src="https://github.com/user-attachments/assets/c8d322d6-03c5-4e11-bf3e-52fa4ec324b7" />
</div>


Do đó phương pháp cắt ảnh sẽ là: Ảnh ở phần No.1, No.2, No.3, No.4 và No.5 lần lượt được cắt lệch theo trục Ox của ảnh gốc thay vì cắt đúng phần tọa độ có sẵn. Cụ thể là offset lệch tương ứng là [8, 4, 0, -4, 8].


<div align="center">
  <img width="1070" height="97" alt="image" src="https://github.com/user-attachments/assets/5ffca7ca-097a-46a0-9bf1-3123015cf1c6" />
</div>


Với phương pháp cắt này, các ảnh được đảm bảo là không bị mất biên bên trái hoặc biên bên phải, vừa đủ trong phần kích cỡ 24x30.


### Gán nhãn dữ liệu

Sau khi có phương pháp cắt ảnh hợp lý rồi thì chúng ta dùng thư viện `Tkinter` của python để tạo GUI gán nhãn. Mỗi một ảnh được đưa cho chúng ta xem và chúng ta nhập nhãn, và nhấn Enter để chia ảnh được gán nhãn vào đúng folder của nó. Việc thiết kế GUI và thực hiện logic chia ảnh theo folder do `deeplearning/label_preview.py` đảm nhiệm.

<div align="center">
  <img width="716" height="558" alt="gacha" src="https://github.com/user-attachments/assets/0064f04e-db28-4272-8306-8f1c7a180abb" />
</div>

Việc tạo GUI này giúp chúng ta tốn ít công sức hơn trong việc dò từng file một và đưa vào folder cụ thể. Đồng thời, tên file của ảnh sau khi được cắt và chia vào đúng folder, sẽ chính là 8 chữ số cuối trong mã băm SHA-256 của ảnh đó luôn.

Sỡ dĩ phải đặt tên file theo mã băm bởi vì chúng ta muốn tránh trường hợp lưu trùng ảnh đã từng có (chả hạn, ảnh đúng ra đã được chia rồi lại bị chia lại vào tập data đang có). Với 25000 ảnh thì tỉ lệ đụng độ tên file khoảng 1.7% nhưng thực nghiệm cho thấy trong quá trình gán nhãn dữ liệu, không có hiện tượng đụng độ theo mã băm, mà ảnh được cắt xong có thể gán nhãn và đưa vào đúng folder ngay.

Các ảnh được cắt và gán nhãn xong sẽ được đưa vào `deep_learning/dataset/archived` đề phòng tình huống mất dữ liệu gốc và tránh trùng lặp với dữ liệu được thêm mới.

### Chia tập dữ liệu thành 3 phần: train, val, test

Sử dụng kĩ thuật Stratified Sampling: Đối với mỗi lớp từ 0 đến 9, chọn ra mặc định 70% train, 15% val, 15% test, chúng ta có dataset được chia trong thư mục data_splited bằng code của `deep_learning/split_dataset.py`.

| Lớp      |   Train   |    Val   |   Test   |   Tổng    |
|:---:     |   :---:   |  :---:   |  :---:   |  :---:    |
| 0        |    1735   |    372   |    372   |   2479    |
| 1        |    1777   |    381   |    380   |   2538    |
| 2        |    1774   |    380   |    381   |   2535    |
| 3        |    1744   |    374   |    373   |   2491    |
| 4        |    1740   |    373   |    373   |   2486    |
| 5        |    1786   |    383   |    382   |   2551    |
| 6        |    1748   |    375   |    374   |   2497    |
| 7        |    1715   |    368   |    367   |   2450    |
| 8        |    1735   |    372   |    372   |   2479    |
| 9        |    1746   |    374   |    374   |   2494    |
| **TỔNG** | **17500** | **3752** | **3748** | **25000** |

### Thiết kế kiến trúc mạng

Các kiến trúc mạng CNN được mô tả trong `deep_learning/artchitectures.py`.

| Thông số | `SimpleCNN` (`simplecnn`) | `SimpleCNN2` (`simplecnn2`) |
| --- | --- | --- |
| Input shape | `(1, 30, 24)` (ảnh xám 1 kênh) | `(1, 30, 24)` (ảnh xám 1 kênh) |
| Số tầng Conv2d | 2 (`1 → 16 → 32`) | 3 (`1 → 32 → 64 → 128`) |
| Kernel / Padding | `3×3`, `padding=1` | `3×3`, `padding=1` |
| Pooling | 2× `MaxPool2d(2)` | 3× `MaxPool2d(2)` |
| Activation | `ReLU` | `ReLU` |
| Batch Normalization | Không | Có (`BatchNorm2d` sau mỗi Conv) |
| Dropout | Không | Có (`0.3` trước FC1, `0.2` trước FC2) |
| Feature map trước Flatten | `32 × 7 × 6 = 1,344` | `128 × 3 × 3 = 1,152` |
| Số tầng Linear (FC) | 2 (`1344 → 64 → num_classes`) | 2 (`1152 → 128 → num_classes`) |
| Tổng số tham số (công thức) | `90,880 + 65 × C` | `240,704 + 129 × C` |
| Tổng tham số (`C = 10`) | 91,530 (trainable: 91,530) | 241,994 (trainable: 241,994) |

Ngoài ra còn kiến trúc ResSE Net nữa, nhưng chúng có vẻ khá phức tạp để nói ở đây.

### Train mạng

Trong quá trình nạp dữ liệu (train, val, test), mỗi ảnh 24x30 được DataLoader đọc lên và tiền xử lý tuần tự: 

- Chuyển sang ảnh xám 1 kênh `[0; 255]`
- Đảm bảo kích thước `(30, 24)` (cao × rộng)
- Dùng ToTensor() chuyển thành tensor `(1, 30, 24)` đồng thời chia 255 để đưa giá trị pixel về `[0.0; 1.0]`
- Chuẩn hóa ảnh theo công thức  `x'= (x - 0.5)/0.5` để đưa giá trị pixel về `[-1.0; 1.0]` giúp model hội tụ ổn định hơn. 

Sau đó các tensor ảnh được gom thành từng batch (mặc định 8 ảnh/batch) tạo thành một tensor 4D có kích thước `(8, 1, 30, 24)` đưa vào mạng train.

Toàn bộ quy trình train mạng được mô tả ở trong `deep_learning/train.py`.

Có thể tăng tốc độ train với mạng phức tạp bằng `notebooks/Train_c_net.ipynb`.

Mặc định là tốc độ học cố định 1e-3, thuật toán tối ưu Adam, Hàm mất mát CrossEntropyLoss và train theo 20 epoch.

<div align="center">
  <img width="1800" height="720" alt="training_curves" src="https://github.com/user-attachments/assets/840fb562-5bf1-40e6-8a50-e7d161566cc8" />
</div>

Kết quả của model được lưu ở dạng `.pt` trong thư mục `deep_learning/models`.

### Đưa mạng vào sử dụng

Các bước để sử dụng model trong `deep_learning/predict.py` cho việc nhận diện số trên captcha:

- Đọc checkpoint, khởi tạo model, nạp trọng số và gọi model.eval() (tắt Dropout, cố định BatchNorm).
- Mở ảnh captcha và cắt 5 mảnh 24×30 theo độ dịch ngang [8, 4, 0, -4, -8].
- Áp dụng đúng quá trình transform như lúc train cho từng mảnh, kết quả ta có được 5 tensor cỡ `(1, 30, 24)`.
- Đưa các tensor qua mạng để phân loại ảnh.
- Ghép thành dãy số captcha cần điền theo đúng thứ tự.

Dãy số captcha thu được cùng với số CCCD đang xét đến sẽ được gửi request để lấy thông tin từ web tra cứu.

## Quy trình sử dụng Project

```powershell
git clone https://github.com/ppap-1264589/CNN_bypass_captcha_UET.git
cd CNN_bypass_captcha_UET
python send_request.py --model deep_learning/models/resse_model.pt --headless False
```

Xem dữ liệu được thu thập trả về ở trong `extracted.csv` và các thông tin được điền một cách tự động trong Chromium Playwright (với điều kiện headless=False trong `send_request.py`). Nếu không cần xem trực quan thông tin điền được thì đặt headless=True.

<div align="center">
  <img width="824" height="260" alt="Capture" src="https://github.com/user-attachments/assets/f196b011-3a77-4445-b6a6-66b5c93f45f7" />
</div>

---

**Đối với các công việc dành cho Developer, xem các thông tin bên dưới:**

### Thu thập dữ liệu

Sử dụng file `notebooks/Crawl_c_dataset.ipynb` để thu thập số lượng lớn dữ liệu trên Google Colab. Cần cho phép kết nối với Google Drive để lưu lại file zip của dataset các ảnh thu được.

Hoặc có thể unzip trực tiếp file `all_datasets.7z` để lấy được tất cả dữ liệu cần có để train model mà không cần phải thu thập dữ liệu

### Tiền xử lý và gán nhãn dữ liệu

Đưa các ảnh vào thư mục deep_learning/dataset ở dạng đã giải nén `.png` bình thường. Sau đó chạy lệnh sau để mở GUI gán nhãn dữ liệu:

```powershell
python deep_learning/label_preview.py
```

Các ảnh được gán nhãn theo folder trong thư mục `deep_learning/dataset_processed`

### Chia tập dữ liệu

```powershell
python deep_learning/split_dataset.py
```

Các tập được chia trong thư mục `deep_learning/dataset_splited`

### Train mạng

Pretrained model được lưu ở `deep_learning/models` có tên là `resse_model.pt`.

Có thể sử dụng file `notebooks/Train_c_net.ipynb` trên Google Colab để tăng tốc quá trình train model.

Nếu muốn train lại model từ dataset đã có, thực hiện các lệnh:

```powershell
python deep_learning/train.py --help #xem các tham số train

python deep_learning/train.py --model simplecnn2 --epochs 20 --batch-size 32 --save-path deep_learning/models/simplecnn2.pt #tham số ví dụ
```

Mặc định, kết quả của model được train lưu ở `deep_learning/models` và có tên là `cnn_model.pt` nếu không có tham số `--save-path`

Đồng thời để lưu lại biểu đồ train mạng từ lịch sử của file `deep_learning/training_history.csv` ta sử dụng lệnh:

```powershell
python deep_learning/plot_history.py --show
```
Kết quả biểu đồ được lưu ở `deep_learning/plots`

### Sử dụng mô hình

```powershell
# Mặc định là sử dụng model pretrained ResSE
python send_request.py --model deep_learning/models/resse_model.pt --headless True
```

Lệnh sẽ mở giả lập browser ngay trên máy tính để thực hiện thao tác nhập liệu và gửi request đến server để thu thập thông tin. Ta có thể xem trực tiếp quá trình điền vào form và bấm nút gửi một cách trực quan. (Để xem được trình duyệt thì phải đặt headless=False trong `send_request.py`)

Tất cả các số CCCD từng được xét đến sẽ được lưu lại ở `all_responses.csv` cùng với trạng thái của số CCCD đó. Các thông tin trích xuất sẽ được `extract_from_body.py` để lưu lại thành các thông tin hữu ích trong file `extracted.csv`.

Mỗi lần khởi động lại, chương trình sẽ đọc từ số CCCD gần nhất đã được lưu trong `all_responses.csv` để tiếp tục thu thập dữ liệu từ số CCCD đó

### Tự động hóa gán nhãn bằng model có sẵn

```powershell
# 1. Xem thử thống kê trước (khuyên dùng)
python deep_learning/auto_labeling.py --dry-run

# 2. Chạy thật, ảnh nào dưới 98% tự tin sẽ tách sang dataset/review để gán tay
python deep_learning/auto_labeling.py --min-conf 0.98 --move-low-conf
```

### Nghiệm thu bộ dữ liệu

Đôi khi chúng ta có thể gán nhãn nhầm cho tập dữ liệu. Do đó `deep_learning/audit_dataset.py` sẽ cho chúng ta biết các file ảnh bị gán nhầm bằng cách sử dụng chính model mà chúng ta đã train trước đó.

```powershell
python deep_learning/audit_dataset.py --model deep_learning/models/cnn_model.pt
```

Thông thường thì người ta dùng model khác để audit lại bộ dữ liệu được tự động gán nhãn, nếu dùng chính model để auto labelling đi audit thì không khác gì "tự đồng ý với chính mình".

## Các Engineering Technique được sử dụng

### Giả lập "giống thao tác của người"

**Vấn đề:** 
Gửi request lặp lại với tốc độ tối đa và khoảng nghỉ cố định dễ gây quá tải phía server, không ổn định và khác với nhịp tương tác thực tế của trình duyệt.

**Phương pháp giải quyết:**  
  - Sử dụng **Playwright** để tương tác trực tiếp qua các phần tử DOM thay vì bắn HTTP request thô.
  - Thêm khoảng nghỉ ngắn `sleep(0.6)` giữa bước điền form và bước nhấn nút.
  - Dùng hàm `natural_delay()` sử dụng phân phối tam giác `random.triangular(0, 1, 0.35)` để tạo độ trễ ngẫu nhiên giữa các lượt.
  - Áp dụng cơ chế nghỉ theo đợt (`cooldown`): sau mỗi đợt ngẫu nhiên từ `40` đến `80` lượt gửi request, tạm dừng lâu hơn với thời lượng `random.uniform(10, 20)`.

<div align="center">
  <img width="655" height="219" alt="delay" src="https://github.com/user-attachments/assets/93c6ab8b-a708-49f9-b80f-df4741c5d7ee" />
</div>

**Kết quả đạt được:**  
Luồng chạy ổn định trên trình duyệt thực, nhịp gửi request tự nhiên và giãn cách hợp lý theo từng đợt thay vì quá đều đặn một cách đáng ngờ.

### Callback đối với ảnh captcha sau mỗi lần gửi

**Vấn đề:**  
Sau mỗi lần nhấn nút tra cứu, server tự sinh một ảnh captcha mới gắn với phiên hiện tại. Nếu gửi thêm một request riêng để tải captcha, server sẽ cấp mã mới và làm lệch captcha so với ảnh hiển thị trên trang.

<div align="center">
  <img width="1344" height="756" alt="session_bound_captcha_diagram_1798792383436" src="https://github.com/user-attachments/assets/6163e047-f8c8-464b-aaed-160ae92d5192" />
</div>

**Phương pháp giải quyết:**  
- Đăng ký cơ chế lắng nghe/bắt response trực tiếp từ trình duyệt của Playwright:
    - Dùng `page.expect_response(lambda r: "captcha.php" in r.url and r.ok)` bao quanh `page.goto(MAIN_URL)` (lượt đầu) và `page.locator('button[name="but_tracuu"]').click()` (các lượt tiếp theo) để thu đúng response `captcha.php` do chính trang tải về.
    - Ghi `capt_response.body()` ra file `preview.png` để hàm `predict_image("preview.png")` đọc và dự đoán ở lượt kế tiếp.

(Lưu ý, file `preview.png` này cũng được dùng trong việc thử nghiệm `crawl_raw_data.py`, nhưng thực tế thì không có vấn đề gì, vì usecase là chỉ chạy thử nghiệm hoặc chạy thực tế)


**Kết quả đạt được:**  
Lấy chính xác ảnh captcha của phiên hiện tại mà không phát sinh thêm request thừa làm sai lệch phiên.

### Extract thông tin rời rạc trong body

**Vấn đề:**  
Dữ liệu trả về nằm trong mã HTML; các thông tin cơ bản (`Số CCCD`, `Họ và tên`, `Ngày sinh`) tách theo bảng `<tr>/<td>`, nhưng phần `Ghi chú` lại chứa nhiều trường rời rạc, không đồng nhất giữa các thí sinh (có người có `HSA`, `SAT`, `IELTS`, có người thiếu; xen kẽ dòng `THPT`, điểm cộng trong ngoặc `(+1,25)`, và định dạng số thập phân dùng dấu phẩy `,` hoặc dấu chấm `.`).

<div align="center">
  <img width="552" height="506" alt="image" src="https://github.com/user-attachments/assets/53f59f44-71c7-46a8-98ef-643277784f0f" />
</div>

**Phương pháp giải quyết:**  
Trong `extract_from_body.py`

- Dùng **`BeautifulSoup`** duyệt các cặp `<tr>/<td>` để lấy 4 trường gốc (`Số CCCD`, `Họ và tên`, `Ngày sinh`, `Ghi chú`), giữ lại xuống dòng từ thẻ `<br>` (`container.get_text("\n", strip=True)`) riêng cho mục `Ghi chú`.

- Viết hàm `parse_note()` **duyệt từng dòng độc lập** để tránh regex của mục này bắt nhầm chữ `"Quy đổi"` của mục khác:
    - Bỏ qua dòng bắt đầu bằng `THPT:`.
    - Tách riêng bằng regex từng nhóm trường: `Điểm xét TN MAX`, `Tổ hợp xét TN`, `HSA 2026` / `Quy đổi HSA` / `Tổ hợp xét HSA` (loại trừ điểm cộng dạng `(+...)` / `(-...)` bằng Regex `[^\s+\-]`), `SAT` / `Quy đổi SAT`, `IELTS` / `Quy đổi IELTS`, và trạng thái `ĐKNV xét tuyển` (`_parse_dknv()`).
    - Chuẩn hóa số thực bằng `_parse_float()` (đổi `,` → `.`)
    - Lưu ra `extracted.csv` bằng `save_csv_row()` có cache tập khóa chính `_SEEN_KEYS` (theo cột đầu tiên là `Số CCCD`) để chống ghi trùng dữ liệu. Trường nào không xuất hiện sẽ để trống `""`.

**Kết quả đạt được:**  
Chuyển đổi dữ liệu HTML thô và `Ghi chú` bán cấu trúc thành bảng CSV chuẩn gồm **18 cột cố định**, xử lý linh hoạt trường hợp thiếu/thừa thông tin, không nhầm lẫn giữa các điểm `Quy đổi` hoặc điểm cộng, và đảm bảo không trùng bản ghi khi chạy nối tiếp nhiều phiên.
Đồng thời trong `all_responses.csv` có phân loại và lưu log phản hồi (`"Bỏ qua"` / `"Có thông tin CCCD"`) để phân biệt giữa số CCCD có và không có thông tin. Các số CCCD khi phát hiện là có thông tin sẽ được xử lý luôn trong pipeline một lượt gửi, không cần phải gửi lại request lần thứ hai.

## Một số hình ảnh về kết quả dự án

Do có rất nhiều CCCD không tham gia xét tuyển UET nên chỉ có một lượng rất ít các CCCD được tìm ra là có dữ liệu tham gia xét tuyển trên hệ thống.

<div align="center">
  <img width="487" height="418" alt="thông tin all responses" src="https://github.com/user-attachments/assets/10a28604-54e8-48fd-8736-4789f90d9067" />
</div>

Mặc dù quá trình thu thập đã bỏ qua danh sách tổ hợp THPT mà họ chọn xét (nếu có), tuy nhiên điểm số nói chung của các thí sinh vẫn rất phong phú. Có người sử dụng tất cả phương thức xét tuyển như THPT, SAT, HSA, có người đăng kí xét tuyển nhưng vì một lý do gì đó mà họ vẫn bị 0 điểm.

<div align="center">
  <img width="1104" height="529" alt="thông tin extracted" src="https://github.com/user-attachments/assets/795c18ce-065d-4362-af00-7872a922c052" />
</div>

## Hạn chế của đề tài
- Hiện tại dự án chỉ sử dụng phương pháp cào cực kì thủ công: Xét theo các nam giới sinh năm 2008, địa bàn thành phố Hà Nội, qua đó dò được 6 chữ số đầu tiên là 001208. Code sẽ cào 10^6 bản ghi tiếp theo. Do đó, tỉ lệ tìm được người có dữ liệu là rất thấp. Nếu muốn đổi sang tỉnh khác, giới tính khác thì sẽ phải sửa trực tiếp trong code.
- Ngoài ra trong những năm tới thì dữ liệu xét tuyển sẽ được xóa đi để thay thế bằng dữ liệu xét tuyển của các thí sinh khóa mới. Nếu điều đó xảy ra có thể sẽ phải refactor code khá nhiều: Từ việc đổi năm sinh cho đến việc đổi tên column cần thu thập nếu xuất hiện phương thức xét tuyển mới.
- Vì là dự án Vibe code nên rất có thể mình không kiểm soát hết được tính đúng đắn của từng dòng code.
