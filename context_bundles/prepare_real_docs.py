"""Turn the approved project files into plain text, with personal data removed.

Only the files in APPROVED are read. Output goes to real_docs/, which is listed in
.gitignore, so the text is never committed. Redaction removes email addresses, Dutch
student numbers (7 digits starting with 4 or 5) and LinkedIn links. A count of each
removal is printed, never the removed values.
"""

import os
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(os.environ.get("APPLIED_AI_ROOT", Path.home() / "Desktop" / "Applied AI"))
OUT = Path(__file__).resolve().parent / "real_docs"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

APPROVED = {
    # output name: (source path under ROOT, kind)
    "qcyber_assignment_form.txt": ("The client project from Qcyber/QCYBER_Applied_AI_Project_Assignment_Q-Cyber_Prompt_Injection_EN (1).docx", "docx"),
    "qcyber_project_plan.txt": ("The client project from Qcyber/Project_Plan_Q-Cyber_v0.1.docx", "docx"),
    "qcyber_jira_tickets.md": ("The client project from Qcyber/Jira_PID_My_Tickets_Sprint1_to_Now.md", "text"),
    "lab_market_research_report.md": ("Agentic AI code/executed/07_market_research_campaign_report.md", "text"),
}

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}")
STUDENT_NUMBER = re.compile(r"\b[45][0-9]{6}\b")
LINKEDIN = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/\S*")


def docx_text(path):
    """Paragraph text from a .docx, one line per paragraph, tables included in reading order."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    lines = []
    for para in root.iter(W + "p"):
        text = "".join(t.text or "" for t in para.iter(W + "t")).strip()
        if text:
            lines.append(text)
    return "\n".join(lines) + "\n"


def redact(text):
    counts = {"email": 0, "student_number": 0, "linkedin": 0}

    def replace(pattern, key, replacement):
        nonlocal text
        found = pattern.findall(text)
        counts[key] += len(found)
        text = pattern.sub(replacement, text)

    replace(EMAIL, "email", "[email removed]")
    replace(STUDENT_NUMBER, "student_number", "[student number removed]")
    replace(LINKEDIN, "linkedin", "[link removed]")
    return text, counts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (rel, kind) in APPROVED.items():
        src = ROOT / rel
        if not src.exists():
            sys.exit(f"Missing approved file: {rel}")
        raw = docx_text(src) if kind == "docx" else src.read_text(encoding="utf-8")
        clean, counts = redact(raw)
        (OUT / name).write_text(clean, encoding="utf-8")
        print(f"{name}: {len(clean.split())} words; removed {counts}")


if __name__ == "__main__":
    main()
