import sys
from pathlib import Path

import fitz
from PIL import Image

ROOT = Path(r"G:\Physics-Guided-Specular-Highlight-Removal\EgoMatch_IEEE_TIP")
pdf = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "main.pdf")
out = ROOT / "page_previews"
out.mkdir(exist_ok=True)
for f in out.glob("*.png"):
    f.unlink()
doc = fitz.open(pdf)
thumbs = []
for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=110)
    p = out / f"page_{i + 1:02d}.png"
    pix.save(p)
    thumbs.append(Image.open(p).convert("RGB"))
cols = 5
w, h = thumbs[0].size
scale = 0.5
tw, th = int(w * scale), int(h * scale)
for start in range(0, len(thumbs), 10):
    chunk = thumbs[start:start + 10]
    rows = (len(chunk) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), "white")
    for j, im in enumerate(chunk):
        sheet.paste(im.resize((tw, th)), ((j % cols) * tw, (j // cols) * th))
    sheet.save(out / f"overview_{start + 1:02d}.png")
print(len(thumbs), "pages")
