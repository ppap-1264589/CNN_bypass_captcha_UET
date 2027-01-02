import hashlib
import io
import os
import shutil
import uuid
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox
from PIL import Image, ImageTk

# ================== CẤU HÌNH ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ARCHIVED_DIR = os.path.join(DATASET_DIR, "archived")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset_processed")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
NUM_PARTS = 5
PART_W, PART_H = 24, 30
PART_OFFSETS_X = [8, 4, 0, -4, -8]  # Độ dịch ngang (px) cho từng phần 1..5 (âm: trái, dương: phải)
SCALE = 5  # Phóng to 5x trên GUI cho dễ nhìn (ảnh lưu vẫn là kích thước cắt gốc)
PRELOAD_AHEAD = 3  # Số ảnh nạp sẵn trước trong RAM để chuyển ảnh tức thì
# ==============================================

INVALID_DIR_CHARS = set('<>:"/\\|?*')


def get_raw_images():
    if not os.path.isdir(DATASET_DIR):
        return []
    with os.scandir(DATASET_DIR) as it:
        return sorted(
            entry.path
            for entry in it
            if entry.is_file() and entry.name.lower().endswith(IMAGE_EXTS)
        )


def move_to_archived(image_path):
    os.makedirs(ARCHIVED_DIR, exist_ok=True)
    basename = os.path.basename(image_path)
    dest_path = os.path.join(ARCHIVED_DIR, basename)

    if os.path.exists(dest_path):
        stem, ext = os.path.splitext(basename)
        dest_path = os.path.join(ARCHIVED_DIR, f"{stem}_{uuid.uuid4().hex[:6]}{ext}")

    shutil.move(image_path, dest_path)
    return dest_path


def crop_image(image_path):
    # Đọc và đóng file handle ngay để Windows không khóa file khi shutil.move
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
        if img.size != (PART_W * NUM_PARTS, PART_H):
            print(
                f"Cảnh báo: {image_path} có kích thước {img.size}, "
                f"sẽ resize về ({PART_W * NUM_PARTS}, {PART_H})"
            )
            img = img.resize((PART_W * NUM_PARTS, PART_H))
        else:
            img = img.copy()

    crops = []
    for i in range(NUM_PARTS):
        offset = PART_OFFSETS_X[i] if i < len(PART_OFFSETS_X) else 0
        left = max(0, min(img.width - PART_W, i * PART_W + offset))
        right = left + PART_W
        crops.append(img.crop((left, 0, right, PART_H)))

    full_disp = img.resize((img.width * SCALE, img.height * SCALE), Image.Resampling.NEAREST)
    crop_disps = [
        crop.resize((crop.width * SCALE, crop.height * SCALE), Image.Resampling.NEAREST)
        for crop in crops
    ]
    return crops, full_disp, crop_disps


def main():
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(ARCHIVED_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Dùng 1 worker nền cho ghi file/move (đảm bảo thứ tự FIFO) và 1 worker nạp sẵn ảnh
    save_executor = ThreadPoolExecutor(max_workers=1)
    preload_executor = ThreadPoolExecutor(max_workers=1)
    created_dirs = set()

    state = {
        "queue": [],
        "skipped": set(),
        "history": [],        # Stack hoàn tác: lưu các ảnh vừa Lưu hoặc Bỏ qua
        "pending_saves": [],  # Các future ghi file đang chạy nền
        "preloaded": {},      # path -> (crops, full_disp, crop_disps)
        "preloading": set(),
        "current_path": None,
        "crops": [],
        "done_count": 0,
        "full_tk": None,
        "crop_tks": [],
        "prefilling": False,
        "closing": False,
    }

    root = tk.Tk()
    root.title("Gán nhãn liên tục từ dataset/ -> dataset_processed/")
    root.resizable(False, False)

    # --- Thanh trạng thái ---
    status_var = tk.StringVar()
    tk.Label(root, textvariable=status_var, font=("Arial", 10, "bold"), fg="#1f4e79").pack(pady=(10, 4))

    # --- Hiển thị ảnh gốc ---
    tk.Label(root, text="Ảnh gốc (120x30)", font=("Arial", 9)).pack(pady=(2, 2))
    full_img_label = tk.Label(root, borderwidth=1, relief="solid")
    full_img_label.pack(padx=15, pady=(0, 10))

    # --- Hiển thị 5 ảnh đã cắt + 5 ô nhập nhãn ---
    tk.Label(
        root,
        text="5 phần đã cắt (24x30) — Nhập nhãn | BackSpace: xóa & lùi ô | Delete: hoàn tác ảnh",
        font=("Arial", 10, "bold"),
    ).pack(pady=(4, 6))

    parts_frame = tk.Frame(root)
    parts_frame.pack(padx=15, pady=5)

    crop_img_labels = []
    entries = []

    def focus_entry(idx):
        if 0 <= idx < NUM_PARTS:
            entries[idx].focus_set()
            entries[idx].select_range(0, tk.END)

    def on_backspace(idx):
        entries[idx].delete(0, tk.END)
        if idx > 0:
            focus_entry(idx - 1)
        return "break"

    def make_validator(idx):
        def validate(action, new_value):
            if new_value == "":
                return True
            if len(new_value) == 1 and new_value.isdigit():
                # Chuyển ô ngay khi nhấn phím (không chờ KeyRelease) để gõ nhanh không bị trễ
                if not state["prefilling"] and action == "1" and idx < NUM_PARTS - 1:
                    root.after_idle(focus_entry, idx + 1)
                return True
            return False

        return (root.register(validate), "%d", "%P")

    for i in range(NUM_PARTS):
        col = tk.Frame(parts_frame, padx=8)
        col.grid(row=0, column=i)

        tk.Label(col, text=f"Phần {i + 1}").pack()
        img_lbl = tk.Label(col, borderwidth=1, relief="solid")
        img_lbl.pack(pady=4)
        crop_img_labels.append(img_lbl)

        entry = tk.Entry(
            col,
            width=6,
            justify="center",
            font=("Arial", 14, "bold"),
            validate="key",
            validatecommand=make_validator(i),
        )
        entry.pack(pady=4)
        entries.append(entry)

    # --- Nút hành động ---
    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=(10, 12))

    save_btn = tk.Button(btn_frame, text="Lưu & Tiếp (Enter)", width=18, font=("Arial", 10, "bold"))
    save_btn.pack(side="left", padx=5)

    undo_btn = tk.Button(btn_frame, text="Hoàn tác (Delete)", width=16, font=("Arial", 10))
    undo_btn.pack(side="left", padx=5)

    skip_btn = tk.Button(btn_frame, text="Bỏ qua", width=10, font=("Arial", 10))
    skip_btn.pack(side="left", padx=5)

    refresh_btn = tk.Button(btn_frame, text="Làm mới", width=10, font=("Arial", 10))
    refresh_btn.pack(side="left", padx=5)

    exit_btn = tk.Button(btn_frame, text="Thoát (Esc)", width=11, font=("Arial", 10))
    exit_btn.pack(side="left", padx=5)

    def flush_pending_saves():
        while state["pending_saves"]:
            fut = state["pending_saves"].pop(0)
            try:
                fut.result()
            except Exception:
                pass

    def close_app(event=None):
        if state["closing"]:
            return
        state["closing"] = True
        flush_pending_saves()
        save_executor.shutdown(wait=True)
        preload_executor.shutdown(wait=False, cancel_futures=True)
        root.destroy()

    def update_undo_state():
        undo_btn.config(state="normal" if state["history"] else "disabled")

    def schedule_preload():
        """Nạp sẵn một vài ảnh kế tiếp ở luồng nền để khi bấm Enter là nhảy ngay."""
        # Bỏ cache những ảnh không còn nằm ở đầu hàng đợi
        upcoming = state["queue"][1 : 1 + PRELOAD_AHEAD]
        for path in upcoming:
            if path in state["preloaded"] or path in state["preloading"]:
                continue
            state["preloading"].add(path)

            def _load(target=path):
                try:
                    data = crop_image(target)
                except Exception:
                    data = None

                def _store():
                    state["preloading"].discard(target)
                    if data is not None and not state["closing"]:
                        state["preloaded"][target] = data

                if not state["closing"]:
                    root.after(0, _store)

            preload_executor.submit(_load)

    def clear_display():
        state["current_path"] = None
        state["crops"] = []
        state["full_tk"] = None
        state["crop_tks"] = []
        full_img_label.config(image="", text="Không còn ảnh raw trong dataset/", width=40, height=4)
        for lbl in crop_img_labels:
            lbl.config(image="", width=8, height=4)
        for e in entries:
            e.delete(0, tk.END)
            e.config(state="disabled")
        save_btn.config(state="disabled")
        skip_btn.config(state="disabled")
        update_undo_state()

    def show_current_image(prefill_labels=None):
        while state["queue"]:
            next_path = state["queue"][0]
            data = state["preloaded"].pop(next_path, None)
            if data is None:
                try:
                    data = crop_image(next_path)
                except Exception as exc:
                    messagebox.showerror("Lỗi đọc ảnh", f"Không thể mở ảnh:\n{next_path}\n\n{exc}")
                    state["skipped"].add(next_path)
                    state["queue"].pop(0)
                    continue

            crops, full_disp, crop_disps = data
            state["current_path"] = next_path
            state["crops"] = crops

            state["full_tk"] = ImageTk.PhotoImage(full_disp)
            full_img_label.config(image=state["full_tk"], text="", width=0, height=0)

            crop_tks = []
            for disp, lbl in zip(crop_disps, crop_img_labels):
                tk_img = ImageTk.PhotoImage(disp)
                crop_tks.append(tk_img)
                lbl.config(image=tk_img, width=0, height=0)
            state["crop_tks"] = crop_tks

            state["prefilling"] = True
            try:
                for i, e in enumerate(entries):
                    e.config(state="normal")
                    e.delete(0, tk.END)
                    if prefill_labels:
                        e.insert(0, prefill_labels[i])
            finally:
                state["prefilling"] = False
            save_btn.config(state="normal")
            skip_btn.config(state="normal")
            update_undo_state()

            status_var.set(
                f"Ảnh: {os.path.basename(next_path)} | Còn lại: {len(state['queue'])} | "
                f"Đã xong: {state['done_count']}"
            )
            focus_entry(0)
            schedule_preload()
            return

        clear_display()
        status_var.set(
            f"Đã xử lý: {state['done_count']} ảnh | Còn lại: 0 ảnh trong '{DATASET_DIR}/'"
        )
        if state["done_count"] > 0:
            messagebox.showinfo(
                "Hoàn tất",
                f"Đã gán nhãn và lưu trữ {state['done_count']} ảnh.\n"
                f"Hiện không còn ảnh mới trong '{DATASET_DIR}/'.",
            )

    def refresh_queue(reset_skipped=False):
        flush_pending_saves()
        if reset_skipped:
            state["skipped"].clear()
        state["preloaded"].clear()
        all_raw = get_raw_images()
        state["queue"] = [p for p in all_raw if p not in state["skipped"]]
        show_current_image()

    def _save_job(raw_path, crops, labels):
        saved_files = []
        for crop, lbl in zip(crops, labels):
            label_dir = os.path.join(OUTPUT_DIR, lbl)
            if label_dir not in created_dirs:
                os.makedirs(label_dir, exist_ok=True)
                created_dirs.add(label_dir)
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            raw_bytes = buf.getvalue()
            name_hash = hashlib.sha256(raw_bytes).hexdigest()[-16:]
            out_path = os.path.join(label_dir, f"{name_hash}.png")
            if not os.path.exists(out_path):
                with open(out_path, "wb") as f:
                    f.write(raw_bytes)
                saved_files.append(out_path)

        archived_path = move_to_archived(raw_path)
        return saved_files, archived_path

    def save_and_next(event=None):
        if not state["current_path"]:
            return "break"

        labels = [e.get().strip() for e in entries]
        if any(lbl == "" for lbl in labels):
            messagebox.showwarning("Thiếu nhãn", "Bạn chưa nhập đủ 5 nhãn!")
            return "break"

        for i, lbl in enumerate(labels, start=1):
            if any(ch in INVALID_DIR_CHARS for ch in lbl) or lbl in (".", ".."):
                messagebox.showwarning(
                    "Nhãn không hợp lệ",
                    f"Nhãn ở Phần {i} ('{lbl}') chứa ký tự không hợp lệ cho tên thư mục.",
                )
                return "break"

        raw_path = state["current_path"]
        crops = state["crops"]

        # Đẩy ghi file & move sang luồng nền để UI nhảy ảnh ngay lập tức
        entry = {
            "action": "save",
            "raw_path": raw_path,
            "labels": labels,
            "saved_files": None,
            "archived_path": None,
            "error": None,
            "future": None,
        }

        def _task():
            try:
                saved_files, archived_path = _save_job(raw_path, crops, labels)
                entry["saved_files"] = saved_files
                entry["archived_path"] = archived_path
            except Exception as exc:
                entry["error"] = exc
                if not state["closing"]:
                    root.after(
                        0,
                        lambda e=exc, p=raw_path: messagebox.showerror(
                            "Lỗi lưu file", f"Có lỗi khi lưu ảnh {os.path.basename(p)}:\n{e}"
                        ),
                    )

        fut = save_executor.submit(_task)
        entry["future"] = fut
        state["pending_saves"].append(fut)
        state["pending_saves"] = [f for f in state["pending_saves"] if not f.done()]

        state["history"].append(entry)
        state["queue"].pop(0)
        state["done_count"] += 1
        show_current_image()
        return "break"

    def undo_last(event=None):
        if not state["history"]:
            return "break"

        entry = state["history"].pop()
        raw_path = entry["raw_path"]

        if entry["action"] == "skip":
            state["skipped"].discard(raw_path)
            if not state["queue"] or state["queue"][0] != raw_path:
                state["queue"].insert(0, raw_path)
            show_current_image()
            return "break"

        # Chờ ghi file nền của đúng ảnh này xong rồi mới xóa & chuyển ngược lại
        if entry["future"] is not None:
            entry["future"].result()

        if entry["error"] is None:
            for out_path in entry["saved_files"] or []:
                try:
                    os.remove(out_path)
                except FileNotFoundError:
                    pass
                except Exception as exc:
                    messagebox.showerror("Lỗi xóa file", f"Không thể xóa:\n{out_path}\n\n{exc}")

            archived_path = entry["archived_path"]
            if archived_path and os.path.exists(archived_path):
                try:
                    shutil.move(archived_path, raw_path)
                except Exception as exc:
                    messagebox.showerror(
                        "Lỗi khôi phục ảnh",
                        f"Không thể chuyển ngược ảnh về dataset/:\n{archived_path}\n\n{exc}",
                    )
                    update_undo_state()
                    return "break"

            state["done_count"] = max(0, state["done_count"] - 1)

        if not state["queue"] or state["queue"][0] != raw_path:
            state["queue"].insert(0, raw_path)
        show_current_image(prefill_labels=entry["labels"])
        return "break"

    def skip_current():
        if not state["current_path"]:
            return
        raw_path = state["current_path"]
        state["skipped"].add(raw_path)
        state["history"].append({"action": "skip", "raw_path": raw_path})
        state["queue"].pop(0)
        show_current_image()

    save_btn.config(command=save_and_next)
    undo_btn.config(command=undo_last)
    skip_btn.config(command=skip_current)
    refresh_btn.config(command=lambda: refresh_queue(reset_skipped=True))
    exit_btn.config(command=close_app)

    root.protocol("WM_DELETE_WINDOW", close_app)
    root.bind("<Return>", save_and_next)
    root.bind("<Delete>", undo_last)
    root.bind("<Escape>", close_app)
    for entry in entries:
        entry.bind("<Delete>", undo_last)
    for i, entry in enumerate(entries):
        entry.bind("<BackSpace>", lambda event, idx=i: on_backspace(idx))

    refresh_queue()
    root.mainloop()


if __name__ == "__main__":
    main()
