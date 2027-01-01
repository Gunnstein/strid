# -*- coding: utf-8 -*-
"""The guide as pages for the browser, from its Markdown files

Only the Markdown which the guide uses is converted: headings, paragraphs,
lists, tables, code, pictures, links, bold and italic text.

This module does not depend on Qt.
"""
import html
import os
import pathlib
import re
import tempfile
import strid

__all__ = ["build_guide", "convert_markdown", "find_guide_folder"]

URL = "https://github.com/gunnstein/strid/blob/master/docs/gui/guide.md"
PAGES = ("guide", "modes-format", "project-format", "verification")
_STYLE = """
body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; color: #222;
       max-width: 900px; margin: 2em auto; padding: 0 1em; line-height: 1.5; }
h1 { font-size: 1.8em; }
h2 { font-size: 1.35em; border-bottom: 1px solid #ccc; padding-bottom: .15em;
     margin-top: 2em; }
h3 { font-size: 1.1em; margin-top: 1.5em; }
table { border-collapse: collapse; margin: .8em 0; }
th, td { border: 1px solid #ccc; padding: .25em .7em; text-align: left; }
th { background: #f0f0f0; }
img { max-width: 100%; border: 1px solid #ddd; }
code { font-family: Consolas, Menlo, monospace; font-size: .92em;
       background: #f3f3f3; padding: .05em .25em; border-radius: 3px; }
pre { background: #f3f3f3; padding: .7em 1em; overflow-x: auto;
      border-radius: 4px; line-height: 1.35; }
pre code { padding: 0; background: none; }
li { margin: .25em 0; }
a { color: #0b5cad; }
"""
_LIST = re.compile(r"(-|\d+\.) +")


def find_slug(title):
    """The name of a heading in a link, as GitHub makes it"""
    text = re.sub(r"[^\w\- ]", "", title.replace("`", "").lower())
    return text.replace(" ", "-")


def _convert_link(url, find_url):
    if re.match(r"[a-z]+:|#", url):
        return url
    name, _, part = url.partition("#")
    if name.endswith(".md"):
        return name[:-3] + ".html" + ("#" + part if part else "")
    return find_url(url) if find_url is not None else url


def _convert_text(text, find_url=None):
    """The text of a paragraph as HTML"""
    out = []
    # Nothing is changed inside `code`
    for i, part in enumerate(re.split(r"`([^`]+)`", text)):
        if i % 2:
            out.append("<code>{0}</code>".format(html.escape(part)))
            continue
        part = html.escape(part, quote=False)
        part = re.sub(
            r"!\[([^\]]*)\]\(([^)]+)\)",
            lambda x: '<img src="{0}" alt="{1}">'.format(
                _convert_link(x[2], find_url), x[1]), part)
        part = re.sub(
            r"\[([^\]]+)\]\(([^)]+)\)",
            lambda x: '<a href="{0}">{1}</a>'.format(
                _convert_link(x[2], find_url), x[1]), part)
        part = re.sub(r"\*\*(\S(?:.*?\S)?)\*\*", r"<strong>\1</strong>", part)
        part = re.sub(r"(?<![\w*])\*(\S(?:.*?\S)?)\*(?![\w*])", r"<em>\1</em>",
                      part)
        out.append(part)
    return "".join(out)


def _convert_blocks(lines, find_url):
    out, i = [], 0

    def is_start(line):
        return (not line.strip() or line.startswith(("#", "```", "|"))
                or _LIST.match(line))
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("```"):
            stop = i + 1
            while stop < len(lines) and not lines[stop].startswith("```"):
                stop += 1
            out.append("<pre><code>{0}</code></pre>".format(
                html.escape("\n".join(lines[i+1:stop]), quote=False)))
            i = stop + 1
        elif line.startswith("#"):
            marks, title = line.split(" ", 1)
            out.append('<h{0} id="{1}">{2}</h{0}>'.format(
                len(marks), find_slug(title),
                _convert_text(title, find_url)))
            i += 1
        elif line.startswith("|"):
            stop = i
            while stop < len(lines) and lines[stop].startswith("|"):
                stop += 1
            rows = [[_convert_text(cell.strip(), find_url)
                     for cell in row.strip().strip("|").split("|")]
                    for row in lines[i:stop]]
            out.append("<table>")
            for number, row in enumerate(rows):
                if number != 1:  # The line below the headers
                    out.append("<tr>{0}</tr>".format("".join(
                        "<t{0}>{1}</t{0}>".format("d" if number else "h", x)
                        for x in row)))
            out.append("</table>")
            i = stop
        elif _LIST.match(line):
            kind = "ul" if line.startswith("-") else "ol"
            out.append("<{0}>".format(kind))
            while i < len(lines) and _LIST.match(lines[i]) and (
                    lines[i].startswith("-") == (kind == "ul")):
                indent = _LIST.match(lines[i]).end()
                item, i = [lines[i][indent:]], i + 1
                # The lines of the item are indented, also after empty lines
                while i < len(lines) and (
                        lines[i].startswith(" "*indent) or (
                            not lines[i].strip() and i + 1 < len(lines)
                            and lines[i+1].startswith(" "*indent))):
                    item.append(lines[i][indent:])
                    i += 1
                content = _convert_blocks(item, find_url)
                if content.count("<p>") == 1 and content.startswith("<p>") \
                        and content.endswith("</p>"):
                    content = content[3:-4]
                out.append("<li>{0}</li>".format(content))
            out.append("</{0}>".format(kind))
        else:
            stop = i + 1
            while stop < len(lines) and not is_start(lines[stop]):
                stop += 1
            out.append("<p>{0}</p>".format(_convert_text(
                " ".join(x.strip() for x in lines[i:stop]), find_url)))
            i = stop
    return "\n".join(out)


def convert_markdown(text, find_url=None):
    """A page of the guide as HTML

    Arguments
    ---------
    text : str
        The Markdown of the page
    find_url : Optional[function]
        Called with the path of a picture or another file, as it is
        written in the page, and returns the address to use.

    Returns
    -------
    str
        The complete page. A link to another Markdown file is a link to
        the HTML file with the same name.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    title = next((x[2:] for x in lines if x.startswith("# ")), "strid")
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>{0}</title><style>{1}</style></head>\n<body>\n{2}\n"
        "</body></html>\n".format(
            html.escape(title), _STYLE, _convert_blocks(lines, find_url)))


def find_guide_folder():
    """The folder with the Markdown files of the guide, None if not found

    It is a part of the installed package, and the folder docs/gui when
    strid is used from its repository.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (os.path.join(here, "guide"),
                   os.path.join(here, "..", "..", "docs", "gui")):
        if os.path.exists(os.path.join(folder, "guide.md")):
            return os.path.normpath(folder)
    return None


def build_guide(folder=None, source=None):
    """Write the guide as HTML files, and return the path of the first page

    Arguments
    ---------
    folder : Optional[str]
        Where to write the files, by default a folder for temporary files.
        The pictures are not copied, the pages point to them.
    source : Optional[str]
        The folder with the Markdown files, see `find_guide_folder`.

    Raises
    ------
    OSError
        If the guide is not found or can not be written
    """
    source = source or find_guide_folder()
    if source is None:
        raise FileNotFoundError("The files of the guide are not found")
    if folder is None:
        folder = os.path.join(tempfile.gettempdir(), "strid-guide-{0}".format(
            strid.__version__))
    os.makedirs(folder, exist_ok=True)

    def find_url(path):
        return pathlib.Path(os.path.join(source, path)).resolve().as_uri()
    for name in PAGES:
        with open(os.path.join(source, name + ".md"), encoding="utf-8") as fp:
            text = fp.read()
        with open(os.path.join(folder, name + ".html"), "w",
                  encoding="utf-8") as fp:
            fp.write(convert_markdown(text, find_url))
    return os.path.join(folder, "guide.html")
