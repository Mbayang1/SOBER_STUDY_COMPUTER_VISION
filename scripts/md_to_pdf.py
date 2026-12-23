
#!/usr/bin/env python3
"""Convert REPORT_PROFESSOR.md into a styled academic HTML and PDF (via Edge)."""
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path


def inline_fmt(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    text = re.sub(r"\$([^$]+?)\$", r"<em>\1</em>", text)  # light math cleanup
    return text


def md_to_html_body(md: str) -> str:
    lines = md.splitlines()
    out = []
    i = 0
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        line = lines[i].rstrip()
        s = line.strip()

        if not s:
            close_lists()
            i += 1
            continue

        if s == "---":
            close_lists()
            out.append("<hr />")
            i += 1
            continue

        # Headings
        m = re.match(r"^(#{1,3})\s+(.+)$", s)
        if m:
            close_lists()
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{inline_fmt(m.group(2))}</h{lvl}>")
            i += 1
            continue

        # Blockquote / Key Takeaway
        if s.startswith("> "):
            close_lists()
            quote_lines = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                quote_lines.append(lines[i].strip()[2:])
                i += 1
            out.append(f'<div class="takeaway">{inline_fmt(" ".join(quote_lines))}</div>')
            continue

        # Images + optional italic caption on next line
        img_m = re.match(r"^!\[(.*?)\]\((.*?)\)$", s)
        if img_m:
            close_lists()
            alt, src = img_m.group(1), img_m.group(2)
            cap = ""
            if i + 1 < len(lines) and lines[i + 1].strip().startswith("*") and lines[i + 1].strip().endswith("*"):
                cap = lines[i + 1].strip()[1:-1]
                i += 1
            out.append(
                f'<figure><img src="{html.escape(src)}" alt="{html.escape(alt)}" />'
                + (f"<figcaption>{inline_fmt(cap)}</figcaption>" if cap else "")
                + "</figure>"
            )
            i += 1
            continue

        # Markdown Table
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-\|]+\|$", lines[i + 1].strip()):
            close_lists()
            headers = [c.strip() for c in s.strip("|").split("|")]
            aligns = []
            for sep in lines[i + 1].strip().strip("|").split("|"):
                sep = sep.strip()
                if sep.endswith(":") and not sep.startswith(":"):
                    aligns.append("right")
                elif sep.startswith(":") and sep.endswith(":"):
                    aligns.append("center")
                else:
                    aligns.append("left")
            i += 2
            rows_html = ["<thead><tr>" + "".join(
                f'<th style="text-align:{aligns[k] if k < len(aligns) else "left"}">{inline_fmt(h)}</th>'
                for k, h in enumerate(headers)
            ) + "</tr></thead><tbody>"]
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows_html.append("<tr>" + "".join(
                    f'<td style="text-align:{aligns[k] if k < len(aligns) else "left"}">{inline_fmt(c)}</td>'
                    for k, c in enumerate(cells)
                ) + "</tr>")
                i += 1
            rows_html.append("</tbody>")
            out.append("<table>" + "".join(rows_html) + "</table>")
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", s):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_fmt(re.sub(r'^[-*]\\s+', '', s))}</li>")
            i += 1
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", s):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{inline_fmt(re.sub(r'^\\d+\\.\\s+', '', s))}</li>")
            i += 1
            continue

        # Paragraph
        close_lists()
        para = [s]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,3}\s|>|\||!\[|[-*]\s|\d+\.\s|---)", lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline_fmt(' '.join(para))}</p>")

    close_lists()
    return "\n".join(out)


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Thermal Facial Regions Study</title>
<style>
  @page {{ size: A4; margin: 18mm 18mm 20mm 18mm; }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    color: #1a202c;
    line-height: 1.52;
    font-size: 10.5pt;
    max-width: 820px;
    margin: 0 auto;
    padding: 10px 18px;
  }}
  h1 {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 17pt; line-height: 1.25; color: #0f172a; margin-bottom: 10px; }}
  h2 {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 13pt; color: #0f766e; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 3px; margin-top: 22px; page-break-after: avoid; }}
  h3 {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 11pt; color: #1e293b; margin-top: 15px; page-break-after: avoid; }}
  p {{ text-align: justify; margin: 7px 0; }}
  ul, ol {{ margin: 6px 0 10px 20px; }}
  li {{ margin-bottom: 4px; text-align: justify; }}
  hr {{ border: 0; border-top: 1px solid #e2e8f0; margin: 16px 0; }}
  code {{ font-family: Consolas, monospace; font-size: 9.2pt; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 8.6pt; font-family: "Segoe UI", Arial, sans-serif; break-inside: avoid; }}
  th, td {{ border-bottom: 1px solid #cbd5e1; padding: 5px 6px; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #0f172a; border-top: 1.5px solid #64748b; border-bottom: 1.5px solid #64748b; }}
  figure {{ margin: 14px auto; text-align: center; break-inside: avoid; }}
  figure img {{ max-width: 96%; max-height: 360px; border: 1px solid #cbd5e1; border-radius: 4px; }}
  figcaption {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 8.8pt; color: #475569; margin-top: 5px; text-align: left; }}
  .takeaway {{
    background: #f0fdfa;
    border-left: 4px solid #0f766e;
    padding: 8px 12px;
    margin: 12px 0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.5pt;
    break-inside: avoid;
  }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def find_browser():
    for cand in (
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def main():
    md_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("REPORT_PROFESSOR.md")
    html_path = md_path.with_suffix(".html")
    pdf_path = md_path.with_suffix(".pdf")

    body = md_to_html_body(md_path.read_text(encoding="utf-8"))
    html_path.write_text(TEMPLATE.format(body=body), encoding="utf-8")
    print(f"Wrote {html_path}")

    browser = find_browser()
    if browser:
        cmd = [
            browser,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True)
        print(f"Wrote {pdf_path}")
    else:
        print(f"Browser not found automatically. Open {html_path} in Edge/Chrome and press Ctrl+P -> Save as PDF.")


if __name__ == "__main__":
    main()


