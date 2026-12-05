import json
import sys
import subprocess
import textwrap
from pathlib import Path

root = Path.home() / "Lacy-AI-Clipper"
name = sys.argv[1] if len(sys.argv) > 1 else "02-pumpkin-soup-reveal.mp4"
source = root / "clips/first_batch" / name
output_dir = root / "clips/python_edits"
output_dir.mkdir(parents=True, exist_ok=True)

with open(root / "clips/first_batch/edit_decision_list.json") as f:
    decisions = json.load(f)

with open(root / "transcripts/full_transcript.json") as f:
    transcript = json.load(f)["transcription"]

clip = next(
    (c for c in decisions["clips"] if
     Path(c["review_file"]).name == name),
    None
)
if clip is None:
    raise SystemExit("ERROR: Clip not found in edit decisions")

cut = clip.get("suggested_cut")
if not isinstance(cut, dict):
    raise SystemExit("ERROR: Suggested cut not found")

start_ms = int(cut["start_ms"])
end_ms = int(cut["end_ms"])

if not source.exists():
    raise SystemExit(f"ERROR: Video missing: {source}")

def ass_time(seconds):
    cs = max(0, round(seconds * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02}:{s:02}.{c:02}"

ass = [
    "[Script Info]",
    "ScriptType: v4.00+",
    "PlayResX: 1080",
    "PlayResY: 1920",
    "WrapStyle: 2",
    "ScaledBorderAndShadow: yes",
    "",
    "[V4+ Styles]",
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    "Style: Reel,Arial,65,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,1,2,70,70,530,1",
    "",
    "[Events]",
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
]

count = 0
for entry in transcript:
    offsets = entry.get("absolute_offsets", {})
    a = int(offsets.get("from", -1))
    b = int(offsets.get("to", -1))
    text = " ".join(entry.get("text", "").split())
    if b <= start_ms or a >= end_ms or not text:
        continue
    if text.startswith("[") or text.startswith("("):
        continue

    a = max(a, start_ms)
    b = min(b, end_ms)
    words = text.split()
    if b <= a or not words:
        continue

    # Approximate word positions within each Whisper segment.
    groups = [words[i:i+6] for i in range(0, len(words), 6)]
    for i, group in enumerate(groups):
        gstart = a + (b-a)*i/len(groups)
        gend = a + (b-a)*(i+1)/len(groups)
        if gend - gstart < 120:
            continue

        caption = " ".join(group)
        caption = caption.replace("{", "").replace("}", "")
        lines = textwrap.wrap(caption, width=26)
        caption = r"\N".join(lines)

        ass.append(
            f"Dialogue: 0,{ass_time((gstart-start_ms)/1000)},"
            f"{ass_time((gend-start_ms)/1000)},"
            f"Reel,,0,0,0,,{caption}"
        )
        count += 1

subtitle = output_dir / (Path(name).stem + ".ass")
subtitle.write_text("\n".join(ass) + "\n", encoding="utf-8")

output = output_dir / (Path(name).stem + "_reel.mp4")
filter_video = (
    "scale=1080:1920:force_original_aspect_ratio=decrease,"
    "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,"
    "setsar=1,"
    f"ass={subtitle}"
)

print(f"Source start: {start_ms/1000:.3f}s", flush=True)
print(f"Captions generated: {count}", flush=True)
print(f"Rendering: {output}", flush=True)

subprocess.run([
    "ffmpeg", "-hide_banner", "-y",
    "-i", str(source),
    "-vf", filter_video,
    "-c:v", "libx264",
    "-preset", "veryfast",
    "-crf", "21",
    "-pix_fmt", "yuv420p",
    "-c:a", "aac",
    "-b:a", "192k",
    "-movflags", "+faststart",
    str(output)
], check=True)

print("SUCCESS:", output)
