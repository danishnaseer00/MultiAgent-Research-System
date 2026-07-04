import json
import re


def _fix_json_backslashes(s: str) -> str:
    """Escape backslashes not followed by a valid JSON escape character."""
    # Valid JSON escapes: " \ / b f n r t u
    return re.sub(r'\\([^"\\/bfnrtu])', r"\\\\\1", s)


def _fix_trailing_commas(s: str) -> str:
    s = re.sub(r",\s*}", "}", s)
    s = re.sub(r",\s*]", "]", s)
    return s


def parse_llm_json(content: str) -> dict:
    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        content = content.rsplit("\n", 1)[0]
        if content.endswith("```"):
            content = content[:-3]
        if content.startswith("json"):
            content = content[4:].strip()
    content = content.strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    content = _fix_json_backslashes(content)

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    content = _fix_trailing_commas(content)

    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(
            f"Failed to parse LLM JSON output: {e.msg}",
            content,
            e.pos,
        )
