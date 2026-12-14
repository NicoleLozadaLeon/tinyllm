"""Downloads Don Quijote (Project Gutenberg ebook #2000) and removes the Gutenberg header and footer
(decision D02). The text stays in UTF-8, with capitals and accents.

  python tools/get_corpus.py /content/drive/MyDrive/tinyllm/data/corpus.txt
"""
import sys
import urllib.request

URL = "https://www.gutenberg.org/cache/epub/2000/pg2000.txt"

raw = urllib.request.urlopen(URL).read().decode("utf-8-sig")
start = raw.index("\n", raw.index("*** START OF")) + 1
end = raw.index("*** END OF")
text = raw[start:end].replace("\r\n", "\n").strip() + "\n"
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
print(f"{len(text.encode('utf-8'))} bytes, {len(text)} characters -> {sys.argv[1]}")
