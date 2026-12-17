import re
import unicodedata

_INVISIBLE = str.maketrans("", "", "\u200b\u200c\u200d\ufeff\u00ad")


def normalize(text: str, *, join_lines: bool) -> str:
    text = unicodedata.normalize("NFKC", text.translate(_INVISIBLE))
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    if join_lines:
        text = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
