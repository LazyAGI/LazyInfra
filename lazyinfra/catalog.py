"""Read the Markdown catalog and resolve chapter, figure and bookmark links."""
from collections import Counter
from dataclasses import dataclass, field
from html import unescape
import json
import re
import unicodedata
from urllib.parse import quote, unquote


SECTIONS = re.compile(r"^## ([A-Z0-9]+\.\d+(?:\.\d+)?) (.+)$", re.M)
SUBSECTIONS = re.compile(r"^(#{3,4}) (.+)$", re.M)


@dataclass
class Chapter:
    slug: str
    cases: list[str] = field(default_factory=list)


@dataclass
class Part:
    id: str
    title: str
    intro: str
    chapters: list[Chapter]

    @property
    def short_title(self):
        return self.title.partition("（")[0].strip()

    @property
    def course_title(self):
        return self.short_title.partition(" · ")[2]


def read_contents(root):
    raw = (root / "contents.md").read_text(encoding="utf-8")
    intro, *blocks = re.split(r"^## (?=(?:Part \d+|附录 [AR]) · )", raw, flags=re.M)
    title, _, intro = intro.removeprefix("# ").partition("\n")
    parts = []
    for block in blocks:
        part_title, _, body = block.partition("\n")
        prefix = part_title.split(" · ", 1)[0]
        part_id = prefix.replace("Part ", "") if prefix.startswith("Part ") else prefix[-1].lower()
        links = list(re.finditer(r"^(  )?- \[[^\n]+\]\(chapters/([a-z0-9-]+)\.md\)$", body, re.M))
        if not links or links[0][1]:
            raise ValueError(f"Expected a chapter link in {part_title}")
        chapters = []
        for link in links:
            if link[1]:
                chapters[-1].cases.append(link[2])
            else:
                chapters.append(Chapter(link[2]))
        parts.append(Part(part_id, part_title, body[:links[0].start()], chapters))
    return title, intro.strip(), parts


def markdown_anchor(title):
    # Match GitHub heading links for the plain-text headings used in the book.
    return "".join(char for char in title.lower().replace(" ", "-")
                   if char in "-_" or unicodedata.category(char)[0] in "LMN")


def site_links(html, source_links):
    def replace(match):
        attribute, path = match.groups()
        if path.startswith(("../labs/", "../figures/")):
            return f'{attribute}="{path.rsplit("/", 1)[1]}"'
        link = unquote(unescape(path)).removeprefix("../").removeprefix("chapters/")
        chapter = link.split("#", 1)[0]
        if attribute == "href" and re.fullmatch(r"[a-z0-9-]+\.md", chapter):
            if link not in source_links:
                raise ValueError(f"Unknown Markdown chapter link: {path}")
            return f'href="{source_links[link]}"'
        return match[0]
    return re.sub(r'\b(href|src)="([^"\n]+)"', replace, html)


def legacy_links(path, targets, source_links):
    """Keep the old directory, article and figure bookmarks usable after renumbering."""
    data = json.loads(path.read_text(encoding="utf-8"))
    redirects = dict(targets)
    old_urls = {}
    for old, (page, new) in data["sections"].items():
        new = quote(new)
        for fragment, url in targets.items():
            if fragment == new or fragment.startswith(new + "-"):
                suffix = fragment[len(new):]
                redirects[old + suffix] = url
                old_urls[page + "#" + old + suffix] = url
    for old, new in data["anchors"].items():
        fragment = quote(old)
        url = new if new.endswith(".html") else targets[quote(new)]
        redirects[fragment] = url
        for section, (page, _) in data["sections"].items():
            if old.startswith(section + "-"):
                old_urls[page + "#" + fragment] = url
                break
    # The old page can reuse section IDs that have different meanings on its replacement.
    for old, new in data.get("page_anchors", {}).items():
        url = targets[quote(new)]
        redirects[old] = url
        old_urls[old] = url
    for old, part in data["parts"].items():
        redirects[f"part-{old}"] = f"contents.html#part-{part}"
    for old, new in data.get("source_links", {}).items():
        source_links[old] = targets[quote(new)]
    return data["pages"], redirects, old_urls, data.get("plates", [])


def subanchor(parent, title):
    return parent + "-" + re.sub(r"[^\w]+", "-", title.lower()).strip("-")


def is_question(label):
    return label.startswith(("问：", "问:"))


def subsections(body, anchor):
    headings = list(SUBSECTIONS.finditer(body))
    parent = anchor
    in_question = False
    for i, heading in enumerate(headings):
        marks, label = heading.groups()
        level = len(marks)
        if level == 3:
            parent = subanchor(anchor, label)
            target = parent
            in_question = is_question(label)
        else:
            target = subanchor(parent, label)
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        yield level, label, target, body[heading.end():end], in_question


def subhead_start(body):
    match = SUBSECTIONS.search(body)
    return match.start() if match else len(body)


def indexed_sections(raw):
    headings = list(SECTIONS.finditer(raw))
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(raw)
        number, title = heading.groups()
        anchor = "topic-" + number.replace(".", "-").lower()
        yield number, title, anchor, raw[heading.end():end]


class Catalog:
    def __init__(self, root, illustrations):
        self.title, self.intro, self.parts = read_contents(root)
        pages = [(slug, part, chapter) for part in self.parts for chapter in part.chapters
                 for slug in (chapter.slug, *chapter.cases)]
        self.reading_order = tuple(slug for slug, _, _ in pages)
        self.locations = {slug: (part, chapter) for slug, part, chapter in pages}
        chapter_dir = root / "chapters"
        files = {path.stem: path for path in chapter_dir.glob("*.md")}
        if len(self.reading_order) != len(files) or set(self.reading_order) != files.keys():
            raise ValueError("Every chapter and family case must appear exactly once in contents.md")
        self.sources = {slug: files[slug].read_text(encoding="utf-8") for slug in self.reading_order}
        self.titles = {slug: source.splitlines()[0].removeprefix("# ") for slug, source in self.sources.items()}
        self.sections = {slug: list(indexed_sections(source)) for slug, source in self.sources.items()}
        self.chapter_numbers = self._validate_numbering()
        self.index = []
        self.headings = {}
        self.source_links = {slug + ".md": slug + ".html" for slug in self.sources}
        targets = self._index_headings()
        self._index_figures(targets, illustrations)
        self.legacy_pages, self.redirects, self.old_urls, self.legacy_plates = legacy_links(
            root / "web" / "legacy-links.json", targets, self.source_links
        )

    def _validate_numbering(self):
        chapter_numbers = {}
        for part in self.parts:
            for chapter in part.chapters:
                title = self.titles[chapter.slug]
                match = re.match(r"第 (\d+) 章 · |附录 ([AR]) · ", title)
                if not match:
                    raise ValueError(f"Missing chapter number: {title}")
                prefix = match[1] or match[2]
                if match[1]:
                    number = int(prefix)
                    if number != len(chapter_numbers) + 1:
                        raise ValueError(f"Chapters out of order: {title}")
                    chapter_numbers[chapter.slug] = number
                numbers = [number for number, *_ in self.sections[chapter.slug]]
                if not numbers or numbers != [f"{prefix}.{i}" for i in range(1, len(numbers) + 1)]:
                    raise ValueError(f"Missing or out-of-order sections in {title}: {numbers}")
                for index, slug in enumerate(chapter.cases, 1):
                    codes = [number for number, *_ in self.sections[slug]]
                    if len(codes) != 1 or codes[0].rpartition(".")[0] not in numbers or not codes[0].endswith(f".{index}"):
                        raise ValueError(f"Expected a numbered family case in {slug}: {codes}")
        return chapter_numbers

    def _index_headings(self):
        targets = {}
        for slug, raw in self.sources.items():
            github_counts = Counter()

            def register(number, anchor, title, body, source_title):
                fragment = quote(anchor)
                url = f"{slug}.html#{fragment}"
                if fragment in targets:
                    raise ValueError(f"Repeated topic anchor: {anchor}")
                targets[fragment] = url
                self.index.append([url, title, self.titles[slug], body[:subhead_start(body)], number])
                source = markdown_anchor(source_title)
                repeat = github_counts[source]
                github_counts[source] += 1
                if repeat:
                    source += f"-{repeat}"
                self.source_links[f"{slug}.md#{source}"] = url

            for number, title, anchor, body in self.sections[slug]:
                register(number, anchor, title, body, f"{number} {title}")
                headings = {"main": [], "faq": []}
                for level, label, target, subsection, question in subsections(body, anchor):
                    headings["faq" if question else "main"].append((level, label, target))
                    register(number, target, label, subsection, label)
                self.headings[anchor] = headings
            for anchor in re.findall(r'<span id="([a-z][\w-]*)"></span>', raw):
                url = f"{slug}.html#{quote(anchor)}"
                targets[quote(anchor)] = url
                self.source_links[f"{slug}.md#{anchor}"] = url
        return targets

    def _index_figures(self, targets, illustrations):
        for (number, _), plates in illustrations.groups.items():
            topic = "topic-" + number.replace(".", "-").lower()
            page = targets[topic].split("#", 1)[0]
            for plate in plates:
                anchor = plate["anchor_id"]
                url = page + "#" + quote(anchor)
                targets[quote(anchor)] = url
                self.source_links[page.removesuffix(".html") + ".md#" + anchor] = url
                for alias in plate.get("anchor_aliases", []):
                    targets[quote(alias)] = url

        # Preserve published figure bookmarks when a chapter replaces its diagrams.
        for plate in illustrations.superseded:
            url = targets[quote(plate["replaced_by"])]
            page = url.split("#", 1)[0].removesuffix(".html")
            for anchor in [plate["anchor_id"], *plate.get("anchor_aliases", [])]:
                targets[quote(anchor)] = url
                self.source_links[f"{page}.md#{anchor}"] = url
