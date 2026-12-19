"""One-off: regenerate social-preview.png (1280x640).

Run once with: python buat_social.py
Manual step stays manual: repo Settings > General > Social preview > upload this file.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
W, H = 1280, 640
BG, FG, MUTED, GREEN, LINE = (15, 23, 42), (241, 245, 249), (148, 163, 184), (52, 211, 153), (51, 65, 85)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)
d.rectangle([80, 128, 220, 138], fill=GREEN)
d.text((80, 170), "telco-churn", fill=FG, font=font(150))
d.text((84, 340), "Telecom customer churn classifier + retention insights",
       fill=MUTED, font=font(40))
y = 410
for chip in ("F1 0.635  |  Recall 0.797  |  AUC 0.842",
             "4 pages: About + Predict + Insights + Refs",
             "Dataset 7,043"):
    f = font(30)
    bb = d.textbbox((0, 0), chip, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.rounded_rectangle([80, y, 80 + tw + 48, y + th + 28], radius=12, outline=LINE, width=2)
    d.text((104, y + 12), chip, fill=FG, font=f)
    y += th + 44
d.text((W - 330, H - 60), "rizuku-v2 / telco-churn", fill=MUTED, font=font(26))

out = BASE / "social-preview.png"
img.save(out)
print("saved", out, img.size)
