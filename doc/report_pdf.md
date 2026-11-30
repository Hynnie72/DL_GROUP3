# report_pdf.py

## Vai trò

`report_pdf.py` đọc kết quả training/evaluation đã lưu và tạo báo cáo PDF bằng tiếng Việt.

Nội dung báo cáo hỗ trợ:

- thông tin tóm tắt thí nghiệm và cấu hình chính;
- thống kê dữ liệu, môi trường phần cứng và kiến trúc từ log;
- lịch sử huấn luyện và bảng chi tiết theo từng epoch;
- metric trên tập test (`summary.json` và kiểm tra lại từ `test_predictions.csv`);
- phân bố sai số, scatter plot actual/predicted và phân tích sai số theo nhóm tuổi;
- biểu đồ training curves (tự vẽ lại từ `training_history.csv`);
- thông tin checkpoint và ghi chú về phần benchmark (chưa đọc số liệu benchmark trực tiếp).

## Dữ liệu đầu vào

Script nhận các tham số đường dẫn sau (mặc định trong `outputs/experiment/`):

- `--history_csv`: `outputs/experiment/training_history.csv` (bắt buộc);
- `--summary_json`: `outputs/experiment/summary.json` (bắt buộc);
- `--train_log`: `outputs/experiment/train.log` (bắt buộc);
- `--predictions_csv`: `outputs/experiment/test_predictions.csv` (tùy chọn);
- `--output`: đường dẫn file PDF đầu ra.

Biểu đồ trong PDF được `report_pdf.py` tự tạo mới trong thư mục tạm từ `training_history.csv` và `test_predictions.csv` (script không đọc `training_history.json`, `evaluation_*.json` hay các file `.png` có sẵn).

## Ngôn ngữ và font

Script cần font hỗ trợ tiếng Việt. Trên Windows, font Arial được tìm tại:

```text
C:\Windows\Fonts\arial.ttf
C:\Windows\Fonts\arialbd.ttf
```

Trên Linux có thể dùng DejaVu Sans.

## Chạy báo cáo

Chạy từ thư mục gốc:

```powershell
python src/report_pdf.py
```

Hoặc chỉ định đường dẫn đầu ra:

```powershell
python src/report_pdf.py --output outputs/experiment/final_report.pdf
```

Kết quả mặc định được lưu tại:

```text
outputs/experiment/final_report.pdf
```
