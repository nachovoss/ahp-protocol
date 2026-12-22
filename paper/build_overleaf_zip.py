"""Copy vector figure PDFs, validate LaTeX integrity, and build Overleaf & arXiv zips."""

from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
RESULTS_FIGURES_DIR = REPO_ROOT / "results" / "figures"
PAPER_FIGURES_DIR = PAPER_DIR / "figures"
MAIN_TEX = PAPER_DIR / "main.tex"
MAIN_BBL = PAPER_DIR / "main.bbl"
REFS_BIB = PAPER_DIR / "references.bib"
OUT_ZIP = PAPER_DIR / "ahp_paper_overleaf.zip"
OUT_ARXIV_ZIP = PAPER_DIR / "ahp_paper_arxiv.zip"

EXPECTED_FIGURES = [
    "fig1_handshake_roc_latency.pdf",
    "fig2_phy_codec_comparison.pdf",
    "fig3_arq_resume_vs_restart.pdf",
    "fig4_e2e_ahp_vs_voice.pdf",
    "fig5_call_spectrogram.pdf",
]


def copy_figures() -> list[Path]:
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for name in EXPECTED_FIGURES:
        src = RESULTS_FIGURES_DIR / name
        if not src.exists() or src.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty source figure: {src}")
        dst = PAPER_FIGURES_DIR / name
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def strip_tex_comments(tex: str) -> str:
    cleaned_lines: list[str] = []
    for line in tex.splitlines():
        # Strip unescaped % comments
        m = re.search(r"(?<!\\)%", line)
        cleaned_lines.append(line[: m.start()] if m else line)
    return "\n".join(cleaned_lines)


def parse_bib_keys(bib_text: str) -> set[str]:
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))


def validate_latex(tex_raw: str, bib_text: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    tex = strip_tex_comments(tex_raw)

    # 1. Check ASCII safety in main.tex (avoids pdflatex Unicode failures)
    non_ascii: list[tuple[int, int, str]] = []
    for lineno, line in enumerate(tex_raw.splitlines(), start=1):
        for colno, ch in enumerate(line, start=1):
            if ord(ch) > 127:
                non_ascii.append((lineno, colno, repr(ch)))
    if non_ascii:
        sample = ", ".join(f"L{ln}:C{cn}={ch}" for ln, cn, ch in non_ascii[:8])
        errors.append(f"Non-ASCII characters found in main.tex ({len(non_ascii)}): {sample}")

    # 2. Validate \cite{...} keys
    bib_keys = parse_bib_keys(bib_text)
    cited_keys: set[str] = set()
    for match in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in match.group(1).split(","):
            key = k.strip()
            if key:
                cited_keys.add(key)
    missing_cites = sorted(cited_keys - bib_keys)
    unused_cites = sorted(bib_keys - cited_keys)
    if missing_cites:
        errors.append(f"Missing BibTeX keys cited in main.tex: {missing_cites}")
    if unused_cites:
        warnings.append(f"Unused BibTeX keys in references.bib: {unused_cites}")

    # 3. Validate \ref{...} / \eqref{...} match \label{...}
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs: set[str] = set()
    for match in re.finditer(r"\\(?:eq)?ref\{([^}]+)\}", tex):
        refs.add(match.group(1).strip())
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errors.append(f"Unresolved \\ref/\\eqref targets: {missing_refs}")

    # 4. Validate \includegraphics paths exist
    inc_paths = [p.strip() for p in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)]
    for rel in inc_paths:
        fig_path = PAPER_FIGURES_DIR / rel
        if not fig_path.exists() or fig_path.stat().st_size == 0:
            errors.append(f"Missing or empty figure referenced by \\includegraphics: {fig_path}")

    # 5. Validate balanced \begin{env} / \end{env}
    stack: list[tuple[str, int]] = []
    token_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
    for lineno, line in enumerate(tex.splitlines(), start=1):
        for m in token_re.finditer(line):
            kind, env = m.group(1), m.group(2).strip()
            if kind == "begin":
                stack.append((env, lineno))
            else:
                if not stack:
                    errors.append(f"Unexpected \\end{{{env}}} at line {lineno} with empty stack.")
                else:
                    top_env, top_line = stack.pop()
                    if top_env != env:
                        errors.append(
                            f"Mismatched environment: \\begin{{{top_env}}} (L{top_line}) closed by \\end{{{env}}} (L{lineno})."
                        )
    for top_env, top_line in stack:
        errors.append(f"Unclosed environment \\begin{{{top_env}}} opened at line {top_line}.")

    return errors, warnings


def parse_bbl_keys(bbl_text: str) -> set[str]:
    return set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl_text))


def validate_bbl(tex_raw: str, bbl_text: str) -> list[str]:
    errors: list[str] = []
    if not bbl_text.strip():
        errors.append("main.bbl is empty.")
        return errors
    tex = strip_tex_comments(tex_raw)
    cited_keys: set[str] = set()
    for match in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in match.group(1).split(","):
            key = k.strip()
            if key:
                cited_keys.add(key)
    bbl_keys = parse_bbl_keys(bbl_text)
    missing_bbl = sorted(cited_keys - bbl_keys)
    if missing_bbl:
        errors.append(f"Cited keys missing from main.bbl: {missing_bbl}")
    return errors


def build_zip(copied_figs: list[Path]) -> Path:
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(MAIN_TEX, arcname="main.tex")
        zf.write(REFS_BIB, arcname="references.bib")
        for fig in copied_figs:
            zf.write(fig, arcname=f"figures/{fig.name}")
    return OUT_ZIP


def build_arxiv_zip(copied_figs: list[Path]) -> Path:
    """Build arXiv submission archive using precompiled main.bbl (no BibTeX run)."""
    with zipfile.ZipFile(OUT_ARXIV_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(MAIN_TEX, arcname="main.tex")
        zf.write(MAIN_BBL, arcname="main.bbl")
        for fig in copied_figs:
            zf.write(fig, arcname=f"figures/{fig.name}")
    return OUT_ARXIV_ZIP


def main() -> int:
    print("=== AHP Overleaf & arXiv Package Builder ===")
    copied = copy_figures()
    print(f"Copied {len(copied)} vector PDF figures to {PAPER_FIGURES_DIR}")

    tex_raw = MAIN_TEX.read_text(encoding="utf-8")
    bib_text = REFS_BIB.read_text(encoding="utf-8")

    errors, warnings = validate_latex(tex_raw, bib_text)
    bib_keys = parse_bib_keys(bib_text)
    print(f"BibTeX entries parsed: {len(bib_keys)}")

    if not MAIN_BBL.exists():
        errors.append(f"Missing precompiled bibliography required for arXiv: {MAIN_BBL}")
    else:
        bbl_text = MAIN_BBL.read_text(encoding="utf-8")
        bbl_keys = parse_bbl_keys(bbl_text)
        print(f"Precompiled .bbl entries parsed: {len(bbl_keys)}")
        errors.extend(validate_bbl(tex_raw, bbl_text))

    for w in warnings:
        print(f"[WARNING] {w}")
    if errors:
        for e in errors:
            print(f"[ERROR]   {e}")
        return 1

    zip_path = build_zip(copied)
    arxiv_path = build_arxiv_zip(copied)
    print(f"Validation PASSED (0 errors, {len(warnings)} warnings).")
    print(f"Created Overleaf bundle: {zip_path} ({zip_path.stat().st_size / 1024.0:.1f} KB)")
    print(f"Created arXiv bundle:    {arxiv_path} ({arxiv_path.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
