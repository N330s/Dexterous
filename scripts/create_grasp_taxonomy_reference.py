from __future__ import annotations

import argparse
import html
from pathlib import Path


GRASPS = [
    {
        "name": "power_grasp",
        "title": "Power Grasp",
        "object": "large solid object",
        "cue": "Whole hand closes around the object with palm support.",
        "svg": "power",
    },
    {
        "name": "precision_grasp",
        "title": "Precision Grasp",
        "object": "small object",
        "cue": "Thumb and fingertip oppose each other for fine placement.",
        "svg": "precision",
    },
    {
        "name": "circular_grasp",
        "title": "Circular Grasp",
        "object": "disk, lid, rim, or circular face",
        "cue": "Digits curve around a circular rim or disk-like feature.",
        "svg": "circular",
    },
    {
        "name": "prismatic_grasp",
        "title": "Prismatic Grasp",
        "object": "box, rectangular part, or elongated prism",
        "cue": "Opposing fingers hold flat or elongated sides.",
        "svg": "prismatic",
    },
    {
        "name": "medium_wrap_grasp",
        "title": "Medium-Wrap Grasp",
        "object": "can, bottle, or medium cylinder",
        "cue": "All fingers wrap partly around a medium-diameter body.",
        "svg": "medium_wrap",
    },
    {
        "name": "sphere_grasp",
        "title": "Sphere Grasp",
        "object": "ball, bowl-like round body, or spherical object",
        "cue": "Fingers spread around the curved surface.",
        "svg": "sphere",
    },
    {
        "name": "tripod_grasp",
        "title": "Tripod Grasp",
        "object": "small cylinder, cap, marker, or compact tool",
        "cue": "Thumb, index, and middle finger form a three-point grasp.",
        "svg": "tripod",
    },
    {
        "name": "thumb_multi_finger_grasp",
        "title": "Thumb-Multi-Finger Grasp",
        "object": "flat object, key-like object, or supported edge",
        "cue": "Thumb presses against two or more supporting fingers.",
        "svg": "thumb_multi",
    },
    {
        "name": "light_tool_grasp",
        "title": "Light-Tool Grasp",
        "object": "pen, small tool, handle, or utensil",
        "cue": "Gentle tool-handle hold, usually thumb plus two fingers.",
        "svg": "light_tool",
    },
]


def style() -> str:
    return """
    <defs>
      <style>
        .skin { fill: #f0b38f; stroke: #7a4b35; stroke-width: 4; stroke-linecap: round; stroke-linejoin: round; }
        .skin2 { fill: none; stroke: #7a4b35; stroke-width: 10; stroke-linecap: round; stroke-linejoin: round; }
        .obj { fill: #78aee8; stroke: #1f4f7a; stroke-width: 5; }
        .obj2 { fill: #95d18d; stroke: #2f6b35; stroke-width: 5; }
        .line { fill: none; stroke: #333; stroke-width: 4; stroke-linecap: round; }
        .label { font: 700 24px Arial, sans-serif; fill: #1f1f1f; }
        .small { font: 16px Arial, sans-serif; fill: #444; }
      </style>
    </defs>
    """


def base_svg(body: str, title: str, cue: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="720" height="520" viewBox="0 0 720 520">
{style()}
<rect width="720" height="520" fill="#f8f8f5"/>
<text x="36" y="48" class="label">{html.escape(title)}</text>
<text x="36" y="78" class="small">{html.escape(cue)}</text>
{body}
</svg>
"""


def palm() -> str:
    return '<ellipse class="skin" cx="350" cy="335" rx="92" ry="112"/>'


def fingers(points: list[tuple[int, int, int, int]]) -> str:
    return "\n".join(f'<path class="skin2" d="M{x1} {y1} Q {(x1+x2)//2} {(y1+y2)//2-35} {x2} {y2}"/>' for x1, y1, x2, y2 in points)


def thumb(x1: int, y1: int, x2: int, y2: int) -> str:
    return f'<path class="skin2" d="M{x1} {y1} Q {(x1+x2)//2-55} {(y1+y2)//2} {x2} {y2}"/>'


def drawing(kind: str) -> str:
    if kind == "power":
        return f"""
<rect class="obj" x="270" y="165" width="145" height="185" rx="28"/>
{palm()}
{fingers([(255, 292, 292, 156), (310, 276, 330, 142), (366, 278, 372, 144), (418, 294, 410, 166)])}
{thumb(438, 350, 390, 245)}
<text x="250" y="455" class="small">palm + all fingers enclose object</text>
"""
    if kind == "precision":
        return f"""
<circle class="obj" cx="376" cy="232" r="28"/>
{palm()}
{fingers([(330, 300, 372, 232)])}
{thumb(428, 335, 394, 235)}
<path class="line" d="M372 232 L394 235"/>
<text x="232" y="455" class="small">thumb and index fingertip contact</text>
"""
    if kind == "circular":
        return f"""
<circle class="obj" cx="352" cy="235" r="78"/>
<circle fill="#f8f8f5" stroke="#1f4f7a" stroke-width="5" cx="352" cy="235" r="36"/>
{palm()}
{fingers([(270, 295, 292, 190), (322, 278, 330, 160), (378, 278, 378, 160), (430, 295, 414, 190)])}
{thumb(438, 345, 414, 255)}
<text x="224" y="455" class="small">curved fingers contact a disk or rim</text>
"""
    if kind == "prismatic":
        return f"""
<rect class="obj" x="266" y="175" width="180" height="120" rx="8"/>
{palm()}
{fingers([(260, 315, 292, 196), (322, 300, 332, 174), (386, 300, 380, 174)])}
{thumb(460, 350, 438, 238)}
<text x="222" y="455" class="small">opposing contacts on flat/prismatic sides</text>
"""
    if kind == "medium_wrap":
        return f"""
<rect class="obj" x="292" y="155" width="118" height="205" rx="58"/>
{palm()}
{fingers([(266, 300, 298, 168), (318, 282, 330, 142), (370, 282, 374, 142), (422, 300, 402, 168)])}
{thumb(442, 352, 400, 255)}
<text x="235" y="455" class="small">fingers wrap around a medium cylinder</text>
"""
    if kind == "sphere":
        return f"""
<circle class="obj2" cx="352" cy="240" r="82"/>
{palm()}
{fingers([(246, 310, 292, 196), (310, 286, 330, 158), (394, 286, 374, 158), (458, 310, 412, 196)])}
{thumb(448, 360, 416, 264)}
<text x="238" y="455" class="small">digits spread around a curved object</text>
"""
    if kind == "tripod":
        return f"""
<circle class="obj" cx="360" cy="235" r="42"/>
{palm()}
{fingers([(310, 300, 346, 236), (382, 300, 374, 236)])}
{thumb(436, 342, 384, 248)}
<text x="235" y="455" class="small">thumb, index, and middle form 3 contacts</text>
"""
    if kind == "thumb_multi":
        return f"""
<rect class="obj" x="294" y="198" width="150" height="54" rx="8"/>
{palm()}
{fingers([(292, 304, 316, 228), (352, 302, 362, 230), (408, 306, 412, 230)])}
{thumb(462, 346, 424, 224)}
<text x="218" y="455" class="small">thumb presses object against multiple fingers</text>
"""
    if kind == "light_tool":
        return f"""
<rect class="obj" x="282" y="216" width="190" height="34" rx="17" transform="rotate(-18 377 233)"/>
{palm()}
{fingers([(310, 302, 354, 232), (372, 304, 386, 232)])}
{thumb(440, 346, 398, 248)}
<text x="238" y="455" class="small">gentle handle/tool grasp with fine control</text>
"""
    raise ValueError(kind)


def card(item: dict) -> str:
    return base_svg(drawing(item["svg"]), item["title"], item["cue"])


def write_index(out_dir: Path) -> None:
    cards = []
    for item in GRASPS:
        cards.append(
            f"""
            <article class="card">
              <img src="{item['name']}.svg" alt="{html.escape(item['title'])}">
              <h2>{html.escape(item['title'])}</h2>
              <p><strong>Taxonomy id:</strong> <code>{html.escape(item['name'])}</code></p>
              <p><strong>Object cue:</strong> {html.escape(item['object'])}</p>
              <p>{html.escape(item['cue'])}</p>
            </article>
            """
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Grasp Taxonomy Reference</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f4f4f2; color: #202020; }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    .subtle {{ color: #666; margin: 0 0 20px; max-width: 980px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; }}
    .card {{ background: #fff; border: 1px solid #d8d8d3; border-radius: 6px; padding: 12px; }}
    img {{ width: 100%; height: auto; background: #f8f8f5; border-radius: 4px; border: 1px solid #eee; }}
    h2 {{ font-size: 17px; margin: 10px 0 6px; }}
    p {{ font-size: 13px; margin: 4px 0; overflow-wrap: anywhere; }}
    code {{ background: #eee; padding: 1px 4px; border-radius: 3px; }}
  </style>
</head>
<body>
  <h1>Grasp Taxonomy Reference</h1>
  <p class="subtle">Original schematic diagrams for the nine active taxonomy classes. These are visual guides for grasp type selection, not calibrated RH56E2 joint commands.</p>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create reference diagrams for the active grasp taxonomy.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/reference/grasp_taxonomy_reference_v1"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for item in GRASPS:
        (args.out_dir / f"{item['name']}.svg").write_text(card(item), encoding="utf-8")
    write_index(args.out_dir)
    print(f"Wrote {len(GRASPS)} grasp reference images to {args.out_dir}")


if __name__ == "__main__":
    main()
