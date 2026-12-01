"""Character classes for CJK text (FR-23), shared by chunking and keyword search. Pure."""

import re

# Han, kana and hangul: the "word" characters of CJK text.
CJK_LETTERS = "぀-ヿ㐀-䶿一-鿿가-힯豈-﫿"
# Plus CJK and full-width punctuation, which tokenizers also count one by one.
CJK_CHAR = re.compile(f"[{CJK_LETTERS}　-〿＀-￯]")
