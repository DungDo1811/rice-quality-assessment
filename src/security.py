"""
Kiểm tra an toàn đầu vào cho ảnh tải lên và đường dẫn thư mục lô.

Giới hạn dung lượng/độ phân giải (chống zip bomb/OOM), xác thực ảnh bằng
PIL.Image.verify() và chuẩn hóa đường dẫn trong batch_dataset để chống
path traversal.
"""
import io
import os
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_PIXELS = 4000 * 4000       # Chống zip bomb / OOM


class ImageValidationError(ValueError):
    pass


def decode_uploaded_image_safe(
    raw_bytes: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> np.ndarray:
    if not raw_bytes:
        raise ImageValidationError("File ảnh rỗng.")
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(f"File vượt quá giới hạn {max_bytes // (1024 * 1024)} MB.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_check:
            img_check.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > max_pixels:
                raise ImageValidationError(f"Độ phân giải {w}x{h} vượt giới hạn cho phép.")
            rgb = np.array(img.convert("RGB"))
    except UnidentifiedImageError as exc:
        raise ImageValidationError("File tải lên không phải ảnh hợp lệ.") from exc
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError("Không thể kiểm tra/đọc file ảnh.") from exc

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def resolve_batch_image_path(base_dir: str, filename: str, allowed_exts: tuple[str, ...]) -> str:
    safe_name = os.path.basename(filename or "")
    if not safe_name or safe_name != filename:
        raise ImageValidationError("Tên file không hợp lệ.")
    if not safe_name.lower().endswith(allowed_exts):
        raise ImageValidationError("Định dạng file không được hỗ trợ.")

    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(base_real, safe_name))
    if os.path.commonpath([base_real, target_real]) != base_real:
        raise ImageValidationError("Truy cập đường dẫn ngoài thư mục cho phép.")
    if not os.path.isfile(target_real):
        raise ImageValidationError("Không tìm thấy file ảnh.")

    return target_real