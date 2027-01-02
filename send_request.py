import argparse
import csv
import random
from datetime import datetime
from pathlib import Path
from time import sleep
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup

from config import MAIN_URL
from deep_learning.auto_labeling import parse_args
from deep_learning.predict import predict_image
from extract_from_body import save_csv_row, save_extracted_info

RESPONSES_CSV = Path("all_responses.csv")
RESPONSE_FIELDS = ("cccd_value", "body", "note")

START_INDEX = 0
LAST_INDEX = 999999
LOG_EVERY = 1

# Delay ngẫu nhiên (giây) thay vì cố định
MIN_DELAY = 1
MAX_DELAY = 2

# Sau mỗi BATCH_SIZE lượt thì nghỉ dài hơn một chút
BATCH_MIN, BATCH_MAX = 40, 80
COOLDOWN_MIN, COOLDOWN_MAX = 10, 30


def natural_delay(min_s=MIN_DELAY, max_s=MAX_DELAY):
    """Sinh thời gian nghỉ ngẫu nhiên lệch về khoảng giữa để tự nhiên hơn."""
    mid = min_s + (max_s - min_s) * 0.35
    return random.triangular(min_s, max_s, mid)


def get_start_index(*csv_paths: Path, default: int = 0) -> int:
    last_id: int | None = None
    for path in csv_paths:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader, None)  # bỏ qua dòng tiêu đề
            for row in reader:
                if not row or not row[0].strip():
                    continue
                try:
                    idx = int(row[0].strip()[-6:])
                except ValueError:
                    continue
                if last_id is None or idx > last_id:
                    last_id = idx
    return last_id if last_id is not None else default


def send_request_action(page, c_index, model_path: str | Path):
    cccd_value = f"001208{c_index:06d}"

    captcha_value, confidence_details = predict_image("preview.png", model_path=model_path)

    page.locator('input[name="txt_CMND"]').fill(cccd_value)
    page.locator('input[name="txt_captcha"]').fill(captcha_value)

    sleep(0.6)

    raw_responses = []

    def on_response(r):
        raw_responses.append((datetime.now().isoformat(), r))

    page.on("response", on_response)
    try:
        with page.expect_response(lambda r: "captcha.php" in r.url and r.ok) as resp_info:
            page.locator('button[name="but_tracuu"]').click()
        page.wait_for_load_state("networkidle")
    finally:
        page.remove_listener("response", on_response)

    for ts, r in raw_responses:
        content_type = r.headers.get("content-type", "").lower()
        if not any(t in content_type for t in ("text", "json", "xml", "javascript", "html")):
            continue
        try:
            body_str = r.body().decode("utf-8", errors="replace")
        except Exception as e:
            print(f"[cannot read body: {e}]")
            continue

        body_str_soup = BeautifulSoup(body_str, "html.parser")

        # Lấy toàn bộ text, nối các thẻ bằng dấu cách và xóa khoảng trắng thừa
        clean_body_text = body_str_soup.get_text(" ", strip=True)

        status = "Không xác định"
        note_flag = ""
        if "Mã xác nhận không đúng" in clean_body_text:
            status = "Captcha sai"
        elif "Thẻ Căn cước không đúng" in clean_body_text:
            status = "Bỏ qua"
        elif "Thí sinh thực hiện đăng ký nguyện vọng" in clean_body_text:
            _, has_bonus = save_extracted_info(body_str_soup, "normal")
            status = "Có thông tin CCCD"
            if has_bonus:
                note_flag = "bonus"
        elif "Kết quả:" in clean_body_text:
            _, has_bonus = save_extracted_info(body_str_soup, "special")
            status = "Có kết quả xét tuyển"
            if has_bonus:
                note_flag = "bonus"

        save_csv_row(
            RESPONSES_CSV,
            RESPONSE_FIELDS,
            {"cccd_value": cccd_value, "body": status, "note": note_flag},
        )

    if c_index % LOG_EVERY == 0 or c_index == LAST_INDEX:
        avg_conf = sum(conf for _, conf in confidence_details) / len(confidence_details)
        print(f"{cccd_value};{captcha_value};{avg_conf:.2f};{status};{note_flag}")

    return resp_info.value





def str_to_bool(value):
    if value.lower() in ("true", "1", "yes"):
        return True
    elif value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Giá trị phải là True hoặc False")

def send_request_parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", 
        required=True, 
        help="Đường dẫn tới file của model. Ví dụ: --model deep_learning/models/resse_model.pt")

    parser.add_argument(
        "--headless", 
        type=str_to_bool,
        required=True, 
        help="Chạy trình duyệt ở chế độ headless hoặc không. Ví dụ: --headless True")
    return parser.parse_args()

def main():
    args = send_request_parse_args()

    start_index = get_start_index(RESPONSES_CSV, default=START_INDEX)
    print(f"Bắt đầu từ số CCCD cuối tìm được là {start_index} (đến {LAST_INDEX})")
    print(f"Curr index;Captcha;Avg Confidence;Status;Note")

    with sync_playwright() as p:
        # Đổi thành True nếu muốn thấy trình duyệt hoạt động, False để chạy nền
        # Mặc định trong google colab là chỉ được chạy nền, không hiển thị trình duyệt (headless=True)
        browser = p.chromium.launch(headless=bool(args.headless))
        try:
            next_cooldown = start_index + random.randint(BATCH_MIN, BATCH_MAX)
            page = browser.new_page()
            with page.expect_response(lambda r: "captcha.php" in r.url and r.ok) as resp_info:
                page.goto(MAIN_URL)

            print(resp_info.value.status, resp_info.value.url)
            capt_response = resp_info.value

            for c_index in range(start_index, LAST_INDEX + 1):
                Path("preview.png").write_bytes(capt_response.body())
                capt_response = send_request_action(page, c_index, args.model)

                if c_index < LAST_INDEX:
                    if c_index >= next_cooldown:
                        pause = random.uniform(COOLDOWN_MIN, COOLDOWN_MAX)
                        print(f"--- Nghỉ giữa đợt {pause:.1f}s ---")
                        sleep(pause)
                        next_cooldown = c_index + random.randint(BATCH_MIN, BATCH_MAX)
                    else:
                        sleep(natural_delay())
        finally:
            sleep(1)
            browser.close()


if __name__ == "__main__":
    main()
