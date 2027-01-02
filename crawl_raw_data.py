from datetime import datetime
from pathlib import Path
from time import sleep

from config import C_URL

from playwright.sync_api import sync_playwright

IMAGE_COUNT = 2
LOG_EVERY = 1
DELAY_SECONDS = 5

dataset_dir = Path(__file__).resolve().parent / "deep_learning" / "dataset"
dataset_dir.mkdir(parents=True, exist_ok=True)

def crawl_data(page, image_count):
    for index in range(1, image_count + 1):
        response = page.goto(C_URL, wait_until="load")

        if response is None or not response.ok:
            status = response.status if response else "không có response"
            raise RuntimeError(f"Lượt {index} tải thất bại: {status}")

        content_type = response.headers.get("content-type", "")
        if not content_type.startswith("image/"):
            raise ValueError(
                f"Lượt {index} không trả về ảnh; Content-Type: {content_type}"
            )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = dataset_dir / f"raw_{timestamp}.png"
        image_path.write_bytes(response.body())

        if index % LOG_EVERY == 0 or index == image_count:
            print(f"Đã tải {index}/{image_count}: {image_path.name}")

        # Browser giữ ảnh hiện tại để bạn xem trước lượt kế tiếp.
        if index < image_count:
            sleep(DELAY_SECONDS)


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        try:
            page = browser.new_page()
            crawl_data(page, IMAGE_COUNT)
        finally:
            sleep(1)
            browser.close()