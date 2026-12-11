"""Place sourced and commissioned illustrations alongside their chapter prose."""
from collections import defaultdict
from html import escape
import json
import re
from pathlib import Path
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

from PIL import Image

from .output import copy_asset, encode_text, output_path, write_if_changed


def markdown_blocks(text):
    """Find paragraph boundaries without splitting a code sample, display equation or diagram."""
    blocks = []
    start = offset = 0
    closer = None
    for line in text.splitlines(keepends=True):
        value = line.strip()
        end = offset + len(line)
        if closer:
            if value == closer:
                closer = None
        elif value.startswith(":::"):
            closer = ":::"
        elif value.startswith(("```", "~~~")):
            closer = re.match(r"^`+|^~+", value)[0]
        elif value == "$$":
            closer = "$$"
        elif not value:
            if text[start:offset].strip():
                blocks.append((start, offset))
            start = end
        offset = end
    if text[start:].strip():
        blocks.append((start, len(text)))
    return blocks


def image_size(path):
    if path.suffix.lower() == ".svg":
        svg = ElementTree.parse(path).getroot()
        box = svg.get("viewBox", "").replace(",", " ").split()
        if len(box) == 4:
            return round(float(box[2])), round(float(box[3]))
        return None
    with Image.open(path) as img:
        return img.size


def citation(label, url):
    if not url:
        return escape(label)
    if urlsplit(url).scheme != "https":
        raise ValueError(f"Expected an HTTPS citation: {url}")
    return f'<a href="{escape(url, quote=True)}">{escape(label)}</a>'


class PlateLibrary:
    def __init__(self, root):
        self.groups = defaultdict(list)
        self.used = set()
        self.superseded = []
        self.directory = root / "illustrations" / "assets"
        files = set()
        anchors = set()
        for path in sorted(self.directory.parent.glob("*.json")):
            for row in json.loads(path.read_text(encoding="utf-8")):
                if row.get("placement", "after") not in {"after", "markdown"}:
                    raise ValueError(f"Invalid illustration placement in {path}: {row['placement']}")
                directory = row.get("directory", "illustrations/assets")
                if directory not in {"illustrations/assets", "figures"}:
                    raise ValueError(f"Invalid illustration directory in {path}: {directory}")
                name = row["file"]
                if Path(name).name != name or not (root / directory / name).is_file():
                    raise ValueError(f"Missing or invalid illustration {name!r} in {path}")
                if name in files:
                    raise ValueError(f"Repeated illustration in chapter manifests: {name}")
                files.add(name)
                for alias in row.get("file_aliases", []):
                    if alias in {"", ".", ".."} or Path(alias).name != alias:
                        raise ValueError(f"Invalid illustration file alias {alias!r} in {path}")
                    if alias in files:
                        raise ValueError(f"Repeated illustration filename: {alias}")
                    files.add(alias)
                for anchor in [row["anchor_id"], *row.get("anchor_aliases", [])]:
                    if anchor in anchors or not re.fullmatch(r"fig-[A-Za-z0-9]+-\d+-\d+", anchor):
                        raise ValueError(f"Repeated or invalid published figure link: {anchor}")
                    anchors.add(anchor)
                if "replaced_by" in row:
                    self.superseded.append(row)
                    continue
                row["dimensions"] = image_size(root / directory / name)
                self.groups[row["section"], row["heading"]].append(row)

    def install(self, dest, legacy_plates=()):
        target = output_path(dest, "plates")
        target.mkdir(exist_ok=True)
        notices = self.directory.parent / "notices"
        credits = ["Infra宝典 · 插图来源与许可", "", "引用图按原作者的许可使用，各图对应的作品页与许可列于下方。部分原图转码为 WebP 或采用局部裁切，图意与标注见正文。"]
        active = [row for group in self.groups.values() for row in group] + self.superseded
        files = {self.directory / row["file"] for row in active if row.get("directory") != "figures"}
        for row in legacy_plates:
            name = row["file"]
            asset = self.directory / name
            if Path(name).name != name or not asset.is_file():
                raise ValueError(f"Missing or invalid illustration {name!r}")
            files.add(asset)
        rows = {row["file"]: row for row in legacy_plates}
        rows.update((row["file"], row) for row in active)
        for name, row in rows.items():
            if row.get("source"):
                credits.append(f'{row["section"]} · {name} · {row["author"]} · {row.get("license","")}\n{row["source"]}\n{row.get("license_url","")}')
        license_texts = {}
        for folder in (notices, self.directory.parent / "licenses"):
            for path in sorted(folder.glob("*.txt")):
                content = path.read_text(encoding="utf-8").strip()
                license_texts.setdefault(content, path.name)
        credits.extend(f"{name}\n\n{content}" for content, name in license_texts.items())
        notice = output_path(dest, "illustration-notices.txt")
        write_if_changed(notice, encode_text("\n\n".join(credits) + "\n"))
        for file in sorted(files):
            copy_asset(file, output_path(dest, Path("plates") / file.name))
        expected = {file.name for file in files}
        # Preserve published image URLs using the current illustration's content.
        for group in self.groups.values():
            for row in group:
                for alias in row.get("file_aliases", []):
                    copy_asset(self.directory / row["file"], output_path(dest, Path("plates") / alias))
                    expected.add(alias)
        for old in target.iterdir():
            if old.is_file() and old.name not in expected:
                old.unlink()

    def render(self, section, heading, markdown, render_prose):
        rows = self.groups.get((section, heading), ())
        if not rows:
            return render_prose(markdown)
        self.used.add((section, heading))
        blocks = markdown_blocks(markdown)
        answer_ends = {end for start, end in blocks if markdown[start:end].lstrip().startswith(":::fold ")}
        positions = defaultdict(list)
        direct_images = {}
        folded = set()
        for row in rows:
            if row.get("placement") == "markdown":
                name = re.escape(row["file"])
                image = re.compile(r'\[!\[[^\n]*?\]\(\.\./figures/' + name
                                   + r'\)\]\(\.\./figures/' + name + r'\)')
                matches = list(image.finditer(markdown))
                if len(matches) != 1:
                    raise ValueError(f'{section} {row["file"]}: expected one Markdown image, got {len(matches)}')
                match = matches[0]
                block = next((start, end) for start, end in blocks
                             if start <= match.start() and match.end() <= end)
                direct_images[row["file"]] = match[0]
                if markdown[block[0]:block[1]].lstrip().startswith(":::flow "):
                    folded.add(row["file"])
                positions[block[1]].append(row)
                continue
            phrase = row["anchor_text"]
            matches = [end for start, end in blocks if phrase in markdown[start:end]]
            if len(matches) != 1:
                raise ValueError(f'{section} {row["file"]}: expected one paragraph containing {phrase!r}, got {len(matches)}')
            positions[matches[0]].append(row)
        output = []
        start = 0
        for end, group in sorted(positions.items()):
            source = markdown[start:end]
            for row in group:
                if row["file"] in direct_images:
                    source = source.replace(direct_images[row["file"]], "", 1)
            passage = render_prose(source).rstrip()
            if end in answer_ends:
                if not passage.endswith("</details>"):
                    raise ValueError(f"Expected a rendered fold at {section} {heading}")
                figures = "".join(self.plate(row) for row in group)
                output.append(passage.removesuffix("</details>") + figures + "</details>")
                start = end
                continue
            if any(row["file"] in folded for row in group):
                if not all(row["file"] in folded for row in group):
                    raise ValueError(f"Mixed illustration placements at {section} {heading}")
                before, separator, steps = passage.rpartition("</summary>")
                if not separator or not steps.endswith("</ol></details>"):
                    raise ValueError(f"Expected a rendered flow example at {section} {heading}")
                # Keep the native plate and its number inside the collapsed example.
                output.append(before + separator + "".join(self.plate(row) for row in group) + steps)
                start = end
                continue
            links = []
            for row in group:
                anchor = row["anchor_id"]
                links.append(f'<a href="#{anchor}">@@PLATE:{anchor}@@</a>')
            refs = '<span class="figure-refs">' + "、".join(links) + "</span>"
            if passage.endswith("</p>"):
                passage = passage[:-4] + refs + "</p>"
            else:
                passage += refs
            output.append(passage)
            output.extend(self.plate(row) for row in group)
            start = end
        output.append(render_prose(markdown[start:]))
        return "\n".join(output)

    @staticmethod
    def plate(row):
        anchor = row["anchor_id"]
        name = quote(row["file"])
        image = name if row.get("directory") == "figures" else f"plates/{name}"
        label = f"@@PLATE:{anchor}@@"
        dimensions = row["dimensions"]
        size = f' width="{dimensions[0]}" height="{dimensions[1]}"' if dimensions else ""
        note = escape(row["caption"])
        aliases = "".join(f'<span class="figure-alias" id="{alias}" aria-hidden="true"></span>'
                          for alias in row.get("anchor_aliases", []))
        if row.get("method") in {"imagegen", "svg"} or not row.get("source"):
            credit = "本书绘制"
            if row.get("method") == "imagegen":
                credit += " · ImageGen"
            elif row.get("method") == "svg":
                credit += " · SVG"
            ref = row.get("reference", "")
            if (isinstance(ref, str) and ref.startswith("https://")
                    and urlsplit(ref).hostname != "ai-infra-atlas.scse1082.chatgpt.site"):
                credit += " · " + citation("技术依据", ref)
        else:
            credit = citation(row["author"], row["source"])
            if row.get("license"):
                credit += " · " + citation(row["license"], row.get("license_url"))
        footer = "" if row.get("caption_only") and not row.get("source") else (
            f'<small>{credit} · <a class="plate-zoom" href="{image}" target="_blank" '
            f'aria-label="查看{label}大图，在新标签页打开">查看大图</a></small>'
        )
        return (
            f'<figure class="book-plate" id="{anchor}">{aliases}<a class="plate-image" href="{image}" target="_blank" '
            f'aria-label="放大{label}，在新标签页打开"><img src="{image}" '
            f'alt="{escape(row.get("alt") or row["caption"], quote=True)}"{size} loading="lazy" decoding="async"></a>'
            f'<figcaption><b>{label}</b>　{note}{footer}</figcaption></figure>'
        )

    def verify(self):
        unknown = self.groups.keys() - self.used
        if unknown:
            raise ValueError(f"Illustrations refer to unknown chapter headings: {sorted(unknown)}")
