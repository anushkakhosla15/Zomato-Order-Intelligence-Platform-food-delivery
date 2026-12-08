import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = {"support.example.invalid"}

def sanitize(text):
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", "[EMAIL]", text)
    text = re.sub(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)", "[CARD]", text)
    text = re.sub(r"(?<!\d)\d{10}(?!\d)", "[PHONE]", text)
    def filter_link(match):
        link = match.group()
        try:
            permitted = urlsplit(link).hostname in ALLOWED_DOMAINS
        except ValueError:
            permitted = False
        return link if permitted else "[LINK REMOVED]"
    text = re.sub(r"https?://[^\s<>\])]+", filter_link, text, flags=re.I)
    return text
