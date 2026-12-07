"""Caption the screen recording with the command behind each change on screen.

    python media/annotate_demo.py            # media/demo_raw.gif -> media/demo.gif

The event times were read off the recording frame by frame: red spikes appearing (the
shift+click), the ellipse growing or shrinking with the red count moving the other way
(shift+scroll), the red vanishing while the waveforms change (alt+x), and the whole grid
rescaling (plain scroll, phy's own zoom). Each caption stays up until the next event.
"""
from pathlib import Path

if __name__ == "__main__":
    from PIL import Image, ImageDraw, ImageFont, ImageSequence

    HERE = Path(__file__).resolve().parent
    # (time in ms, keys, what it does). Keys in None = phy's own control, not the plugin's.
    EVENTS = [
        (0, None, "a unit selected; the FeatureView is on the right"),
        (4430, "shift+click", "on a box: its contour, and the spikes outside it in red in every box"),
        (7050, "scroll", "phy's zoom"),
        (8040, "shift+scroll", "up: widen the contour (sigma up), fewer spikes outside"),
        (10060, "shift+scroll", "down: tighten the contour (sigma down), more spikes outside"),
        (13050, "shift+scroll", "up: widen again"),
        (19280, "alt+x", "split: outside -> new cluster labelled noise; inside -> selected"),
        (21480, "shift+scroll", "down: tighten, on the cleaned unit"),
        (22300, "shift+scroll", "up: widen"),
        (22900, "scroll", "phy's zoom"),
        (24920, "alt+x", "split again"),
    ]
    BAR = 74
    key_font = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 36)
    text_font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 32)

    src = Image.open(HERE / "demo_raw.gif")
    frames, durations, t = [], [], 0
    for f in ImageSequence.Iterator(src):
        d = f.info.get("duration", 100)
        rgb = f.convert("RGB")
        keys, text = [(k, s) for (t0, k, s) in EVENTS if t0 <= t][-1]
        out = Image.new("RGB", (rgb.width, rgb.height + BAR), (24, 24, 24))
        out.paste(rgb, (0, 0))
        draw = ImageDraw.Draw(out)
        x, y = 24, rgb.height + BAR // 2
        if keys:
            w = draw.textlength(keys, font=key_font)
            draw.rounded_rectangle((x - 10, y - 26, x + w + 10, y + 26), radius=8,
                                   fill=(255, 210, 0) if keys != "scroll" else (120, 120, 120))
            draw.text((x, y), keys, font=key_font, fill=(0, 0, 0), anchor="lm")
            x += w + 34
        draw.text((x, y), text, font=text_font, fill=(235, 235, 235), anchor="lm")
        frames.append(out.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
        durations.append(d)
        t += d
    frames[0].save(HERE / "demo.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True, disposal=1)
    print(f"wrote {HERE / 'demo.gif'}: {len(frames)} frames, {t / 1000:.1f} s")
