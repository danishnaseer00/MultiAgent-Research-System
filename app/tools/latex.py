import shutil
import subprocess
import tempfile
from pathlib import Path


def pdflatex_available() -> bool:
    return shutil.which("pdflatex") is not None


def compile_latex(
    latex: str,
    filename: str = "paper",
    passes: int = 3,
    timeout: int = 60,
) -> tuple[bool, str]:
    """Compile LaTeX in an isolated temp directory.

    Returns ``(ok, log)`` instead of raising so the writer agent can feed the
    log back into a repair step.
    """
    if not pdflatex_available():
        return False, "pdflatex not found; compile step skipped"

    tmpdir = tempfile.mkdtemp(prefix="latex-")
    try:
        tex_path = Path(tmpdir) / f"{filename}.tex"
        tex_path.write_text(latex, encoding="utf-8")

        log_parts: list[str] = []
        for _ in range(passes):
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
                timeout=timeout,
            )
            log_parts.append(proc.stdout or "")
            if proc.returncode != 0:
                break

        pdf_path = Path(tmpdir) / f"{filename}.pdf"
        ok = pdf_path.exists() and pdf_path.stat().st_size > 0
        log = "\n".join(log_parts)[-4000:]
        return ok, log
    except subprocess.TimeoutExpired:
        return False, "pdflatex timed out"
    except OSError as exc:
        return False, f"pdflatex could not start: {exc}"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def compile_latex_pdf(latex: str, filename: str = "paper") -> tuple[bytes | None, str]:
    """Compile and return the PDF bytes, for the HTTP endpoint."""
    if not pdflatex_available():
        return None, "pdflatex not found; is texlive installed?"

    tmpdir = tempfile.mkdtemp(prefix="latex-")
    try:
        tex_path = Path(tmpdir) / f"{filename}.tex"
        tex_path.write_text(latex, encoding="utf-8")

        log_parts: list[str] = []
        for _ in range(3):
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", f"{filename}.tex"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=60,
            )
            log_parts.append(proc.stdout or "")

        pdf_path = Path(tmpdir) / f"{filename}.pdf"
        if not pdf_path.exists():
            return None, "\n".join(log_parts)[-4000:]
        return pdf_path.read_bytes(), "\n".join(log_parts)[-4000:]
    except subprocess.TimeoutExpired:
        return None, "pdflatex timed out"
    except OSError as exc:
        return None, f"pdflatex could not start: {exc}"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
