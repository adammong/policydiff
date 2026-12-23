"""Draw the cursor and captions on the frames from demo.mjs and encode them: demo_encode.py RUN_DIR OUT.mp4"""
import json, pathlib, sys

import av
from PIL import Image, ImageDraw, ImageFont

run, out = pathlib.Path(sys.argv[1]), sys.argv[2]
track = json.loads((run / "track.json").read_text())
K, W, H, BAR, SS = 4 / 3, 1920, 1080, 120, 3
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
big, small = ImageFont.truetype(FONT, 38), ImageFont.truetype(FONT, 26)

shape = [(0, 0), (0, 17), (4, 13.2), (6.6, 19.2), (9.4, 18), (6.9, 12.2), (12.3, 12.2)]
arrow = Image.new("RGBA", (16 * 2 * SS, 22 * 2 * SS))
ImageDraw.Draw(arrow).polygon([((x + 1) * 2 * SS, (y + 1) * 2 * SS) for x, y in shape], fill="white", outline="black", width=2 * SS)
arrow = arrow.resize((32, 44), Image.LANCZOS)

box = av.open(out, "w", options={"movflags": "faststart"})
video = box.add_stream("libx264", rate=30)
video.width, video.height, video.pix_fmt = W, H + BAR, "yuv420p"
video.options = {"crf": "20", "preset": "slow"}
for i, t in enumerate(track):
    im = Image.new("RGB", (W, H + BAR), "#24222d")
    im.paste(Image.open(run / "frames" / f"{i:05d}.jpg").convert("RGB").resize((W, H)), (0, 0))
    d = ImageDraw.Draw(im, "RGBA")
    d.text((W / 2, H + BAR / 2), t["caption"], font=big, fill="#f0eef4", anchor="mm")
    x, y = t["x"] * K, t["y"] * K
    if t["click"]:
        r = 14 + (8 - t["click"]) * 4
        d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 255, 255, 28 * t["click"]), width=4)
    if t["drag"]:
        w = d.textlength(t["drag"], font=small) + 40
        left = min(x + 18, W - w - 8)
        d.rounded_rectangle((left, y + 26, left + w, y + 74), 10, fill="#f0eef4")
        d.text((left + 20, y + 50), t["drag"], font=small, fill="#121117", anchor="lm")
    if not t["hide"]:
        im.paste(arrow, (round(x) - 2, round(y) - 2), arrow)
    for p in video.encode(av.VideoFrame.from_image(im)):
        box.mux(p)
for p in video.encode():
    box.mux(p)
box.close()
print(out, round(pathlib.Path(out).stat().st_size / 1e6, 1), "MB", round(len(track) / 30, 1), "s")
