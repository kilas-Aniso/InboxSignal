"""The five email labels. Code uses the ids; reports may show the display names."""

LABELS = ("REJECTED", "INTERVIEW", "ASSESSMENT", "RECEIVED", "OTHER")

DISPLAY_NAMES = {
    "REJECTED": "Rejected",
    "INTERVIEW": "Interview",
    "ASSESSMENT": "Online Assessment",
    "RECEIVED": "Application Received",
    "OTHER": "Other",
}


def normalize_label(raw: str) -> str:
    """Map a dataset label like 'rejected' to its id like 'REJECTED'."""
    label = raw.strip().upper()
    if label not in LABELS:
        raise ValueError(f"unknown label {raw!r}; expected one of {LABELS}")
    return label
