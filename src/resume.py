"""Lưu checkpoint sang một thư mục bền (Google Drive) để chạy tiếp khi Colab bị ngắt.

Dùng luân phiên hai ngăn `slot0`, `slot1` và ghi đè tại chỗ: không tạo rác trong thùng rác của Drive, và
nếu bị ngắt đúng lúc đang ghi ngăn này thì ngăn kia vẫn còn. Drive tải lên ngầm nên một tệp có thể tới nơi
không trọn vẹn; vì vậy meta.json ghi SHA-256 của từng tệp và chỉ ngăn nào khớp hết mới được dùng.
"""
import hashlib
import json
import os

CHUNK = 1 << 24


def copy_hash(src, dst):
    h = hashlib.sha256()
    with open(src, "rb") as f, open(dst, "wb") as g:
        while b := f.read(CHUNK):
            h.update(b)
            g.write(b)
    return h.hexdigest()


class SlotStore:
    """`tag` nhận diện đúng một lần huấn luyện (cấu hình + dữ liệu); ngăn có tag khác coi như trống."""

    def __init__(self, root, tag):
        self.slots, self.tag = [os.path.join(root, f"slot{i}") for i in (0, 1)], tag
        for s in self.slots:
            os.makedirs(s, exist_ok=True)

    def _meta(self, slot):
        try:
            with open(os.path.join(slot, "meta.json"), encoding="utf-8") as f:
                m = json.load(f)
            return m if m.get("tag") == self.tag else {}
        except (OSError, ValueError):
            return {}

    def _write_meta(self, slot, meta):
        with open(os.path.join(slot, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)

    def save(self, ckpt, step):
        slot = min(self.slots, key=lambda s: self._meta(s).get("step", -1))      # ngăn cũ hơn
        self._write_meta(slot, {})                                               # đang ghi dở: chưa dùng được
        files = {n: copy_hash(os.path.join(ckpt, n), os.path.join(slot, n)) for n in sorted(os.listdir(ckpt))}
        self._write_meta(slot, {"tag": self.tag, "step": step, "files": files})

    def restore(self, dest_root):
        """Chép checkpoint mới nhất còn nguyên vẹn về máy; trả về (đường dẫn, step) hoặc (None, 0)."""
        found = [(m["step"], s, m["files"]) for s in self.slots if (m := self._meta(s))]
        for step, slot, files in sorted(found, reverse=True):
            dest = os.path.join(dest_root, f"checkpoint-{step}")
            os.makedirs(dest, exist_ok=True)
            try:
                if all(copy_hash(os.path.join(slot, n), os.path.join(dest, n)) == h for n, h in files.items()):
                    return dest, step
            except OSError as e:
                print(f"[chú ý] không đọc được {slot}: {e}")
            print(f"[chú ý] checkpoint ở bước {step} không nguyên vẹn, thử ngăn còn lại")
        return None, 0

    def clear(self):
        """Trả lại dung lượng (làm rỗng tệp tại chỗ)."""
        for s in self.slots:
            for n in os.listdir(s):
                open(os.path.join(s, n), "wb").close()
