"""Utilities for section identification, normalization, and noise detection in scientific papers."""

import re
from typing import Optional

_SECTION_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Contributions
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?(?:the\s+)?main\s+contributions?(?:\s+can\s+be\s+summarized)?", re.IGNORECASE), "contributions"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?contributions?(?:\s*:)?$", re.IGNORECASE), "contributions"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?key\s+contributions?", re.IGNORECASE), "contributions"),

    # Abstract
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?abstract(?:\s*:)?$", re.IGNORECASE), "abstract"),

    # Introduction
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?introduction(?:\s*:)?$", re.IGNORECASE), "introduction"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?overview(?:\s*:)?$", re.IGNORECASE), "introduction"),

    # Related work & Background
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?related\s+work(?:\s*:)?$", re.IGNORECASE), "related work"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?background(?:\s*:)?$", re.IGNORECASE), "background"),

    # Methodology / Approach / Architecture
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?(?:proposed\s+)?(?:methodology|method|methods)(?:\s*:)?$", re.IGNORECASE), "methodology"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?(?:proposed\s+)?approach(?:\s*:)?$", re.IGNORECASE), "methodology"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?(?:model\s+)?architecture(?:\s*:)?$", re.IGNORECASE), "methodology"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?training\s+recipe(?:\s*:)?$", re.IGNORECASE), "methodology"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?system\s+design(?:\s*:)?$", re.IGNORECASE), "methodology"),

    # Experiments & Datasets
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?experiments?(?:\s*:)?$", re.IGNORECASE), "experiments"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?experimental\s+(?:setup|design|settings?)(?:\s*:)?$", re.IGNORECASE), "experiments"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?datasets?(?:\s+and\s+metrics?)?(?:\s*:)?$", re.IGNORECASE), "dataset"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?benchmarks?(?:\s*:)?$", re.IGNORECASE), "dataset"),

    # Results & Evaluation
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?(?:experimental\s+)?results?(?:\s*:)?$", re.IGNORECASE), "results"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?evaluation(?:\s*:)?$", re.IGNORECASE), "results"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?key\s+findings?(?:\s*:)?$", re.IGNORECASE), "results"),

    # Discussion & Limitations
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?discussion(?:\s*:)?$", re.IGNORECASE), "discussion"),
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?limitations?(?:\s*:)?$", re.IGNORECASE), "limitations"),

    # Conclusion
    (re.compile(r"^(?:(?:\d+\.?)?\s*)?conclusions?(?:\s+and\s+future\s+work)?(?:\s*:)?$", re.IGNORECASE), "conclusion"),

    # Non-technical sections (Noise for technical queries)
    (re.compile(r"^(?:core\s+)?contributors?(?:\s*:)?$", re.IGNORECASE), "contributors"),
    (re.compile(r"^acknowledg?ments?(?:\s*:)?$", re.IGNORECASE), "acknowledgments"),
    (re.compile(r"^references?(?:\s*:)?$", re.IGNORECASE), "references"),
    (re.compile(r"^appendix(?:\s+[A-Za-z0-9]+)?(?:\s*:)?$", re.IGNORECASE), "appendix"),
]

_CONTRIBUTORS_PATTERN = re.compile(
    r"(?:core\s+contributors|contributors|author\s+contributions)\b", re.IGNORECASE
)
_REFERENCES_ITEM_PATTERN = re.compile(r"^\s*\[\d+\]\s+[A-Z]", re.MULTILINE)


def infer_section_from_text(text: str, default: Optional[str] = None) -> Optional[str]:
    """Scan candidate lines in the text to identify recognized scientific paper section headers."""
    if not text:
        return default

    # Check top lines first
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[:8]:
        for pattern, section_name in _SECTION_PATTERNS:
            if pattern.search(line):
                return section_name

    # Check for inline contribution declarations anywhere in the chunk
    if re.search(r"\bmain\s+contributions?\s+(?:are|can\s+be|include)\b", text, re.IGNORECASE):
        return "contributions"

    # Check for inline limitation declarations
    if re.search(r"\b(?:our\s+work\s+has\s+several\s+limitations|primary\s+limitation|main\s+limitation)\b", text, re.IGNORECASE):
        return "limitations"

    return default


def is_contributor_or_author_noise(text: str) -> bool:
    """Return True if chunk is predominantly a contributor or author list."""
    if not text:
        return False

    lower = text.lower()
    if "core contributors" in lower or "contributors\n" in lower or "contributors\r\n" in lower:
        # Check density of comma-separated names
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        comma_lines = sum(1 for l in lines if l.count(",") >= 3)
        if comma_lines >= 2 or len(text.split(",")) >= 8:
            return True

    # Check if text is just author metadata and affiliations
    if "email:" in lower and ("department of" in lower or "university" in lower or "laboratory" in lower):
        if len(text.split()) < 80:
            return True

    return False


_REF_INDICATORS: list[re.Pattern] = [
    re.compile(r"arxiv(?:\.org|:|\s+preprint)", re.IGNORECASE),
    re.compile(r"(?:19\d\d|20\d\d)\.(?:\s+URL|\s+arXiv|\s+In\s+|$)", re.IGNORECASE),
    re.compile(r"\b(?:in\s+proceedings|conference\s+on|journal\s+of|symposium\s+on|technical\s+report|transactions\s+on)\b", re.IGNORECASE),
    re.compile(r"\[\d+\]\s+[A-Z]"),
    re.compile(r"pages\s+\d+[–\-]\d+", re.IGNORECASE),
]


def is_pure_references(text: str) -> bool:
    """Return True if chunk consists predominantly of bibliography citations, DOIs, arXiv preprints, or [1], [2], etc."""
    if not text:
        return False
    lower = text.lower()
    first_line = text.strip().splitlines()[0].strip().lower()
    if first_line in ("references", "references:", "bibliography"):
        return True
    if lower.strip().startswith("references\n") or lower.strip().startswith("references\r\n"):
        return True
    ref_score = sum(len(p.findall(text)) for p in _REF_INDICATORS)
    if ref_score >= 3:
        return True
    if "arxiv" in lower and ref_score >= 2:
        return True
    return False


def clean_evidence_text(text: str) -> str:
    """Strip leading OCR chart/diagram fragments before the first coherent sentence or heading."""
    if not text:
        return ""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if re.search(r'^(?:Figure\s+\d+|Table\s+\d+|The\s+main|We\s+|In\s+this|Abstract|\d+\.?\s+[A-Z])', stripped, re.IGNORECASE):
            return '\n'.join([l.strip() for l in lines[i:] if l.strip()])
    return '\n'.join([l.strip() for l in lines if l.strip()])


def is_non_technical_noise(text: str) -> bool:
    """Detect whether chunk contains non-technical noise (author dumps, bibliography, etc.)."""
    return is_contributor_or_author_noise(text) or is_pure_references(text)
