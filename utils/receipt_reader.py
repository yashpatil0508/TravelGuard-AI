"""OCR receipt scanning and structured amount/description extraction."""

import re
from typing import Dict, Any
from PIL import Image

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None
    PYTESSERACT_AVAILABLE = False


def parse_receipt_text(raw_text: str) -> Dict[str, Any]:
    """Extract total amount, merchant/description, and currency clues from receipt text."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    merchant = lines[0] if lines else "Receipt Expense"

    total_patterns = [
        r"(?:grand\s*total|total\s*amount|net\s*total|total|amount\s*paid)\s*[:\-]?\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d{1,2})?)",
        r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d{1,2})?)",
    ]

    extracted_amount = None
    for pattern in total_patterns:
        matches = re.findall(pattern, raw_text, flags=re.IGNORECASE)
        if matches:
            numeric_vals = []
            for m in matches:
                try:
                    numeric_vals.append(float(m.replace(",", "")))
                except ValueError:
                    continue
            if numeric_vals:
                extracted_amount = max(numeric_vals)
                break

    if extracted_amount is None:
        all_nums = re.findall(r"\b(\d{2,6}(?:\.\d{1,2})?)\b", raw_text)
        if all_nums:
            extracted_amount = max(float(n) for n in all_nums)

    return {
        "merchant": merchant[:80],
        "amount": round(extracted_amount, 2) if extracted_amount is not None else None,
        "raw_text": raw_text,
    }


def read_receipt_image(image_source: Any) -> Dict[str, Any]:
    """Run OCR on an uploaded receipt image and return parsed expense fields."""
    if not PYTESSERACT_AVAILABLE:
        return {
            "success": False,
            "error": "pytesseract is not installed. Run `pip install pytesseract` and install Tesseract OCR.",
            "merchant": None,
            "amount": None,
            "raw_text": "",
        }

    try:
        img = Image.open(image_source)
        raw_text = pytesseract.image_to_string(img)
        parsed = parse_receipt_text(raw_text)
        return {
            "success": True,
            "error": None,
            **parsed,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": f"OCR failed: {exc}",
            "merchant": None,
            "amount": None,
            "raw_text": "",
        }
