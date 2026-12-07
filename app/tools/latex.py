import shutil
import subprocess
import tempfile
from pathlib import Path


def pdflatex_available() -> bool:
    return shutil.which("pdflatex") is not None


def _compile(
    latex: str,
    filename: str,
    keep_pdf: bool,
) -> tuple[bool, str, bytes | None]:
    if not pdflatex_available():
        return False, "pdflatex not found; compile step skipped", None

    tmpdir = tempfile.mkdtemp(prefix="latex-")
    try:
        tex_path = Path(tmpdir) / f"{filename}.tex"
        tex_path.write_text(latex, encoding="utf-8")

        log_parts: list[str] = []
        for _ in range(3):
            proc = subprocess.run(
                [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    f"{filename}.tex",
                ],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            log_parts.append(proc.stdout or "")
            if proc.returncode != 0:
                break

        pdf_path = Path(tmpdir) / f"{filename}.pdf"
        ok = pdf_path.exists() and pdf_path.stat().st_size > 0
        pdf = pdf_path.read_bytes() if keep_pdf and ok else None
        return ok, "\n".join(log_parts)[-4000:], pdf
    except subprocess.TimeoutExpired:
        return False, "pdflatex timed out", None
    except OSError as exc:
        return False, f"pdflatex could not start: {exc}", None
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def compile_latex(latex: str, filename: str = "paper") -> tuple[bool, str]:
    """Compile and return ``(ok, log)`` for the writer repair loop."""
    ok, log, _ = _compile(latex, filename, keep_pdf=False)
    return ok, log


def compile_latex_pdf(latex: str, filename: str = "paper") -> tuple[bytes | None, str]:
    """Compile and return ``(pdf_bytes, log)`` for the HTTP endpoint."""
    ok, log, pdf = _compile(latex, filename, keep_pdf=True)
    return (pdf if ok else None), log
