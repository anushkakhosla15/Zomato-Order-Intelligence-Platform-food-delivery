from pathlib import Path

def table(headers, rows):
    def cell(value):
        return (f"{value:.6g}" if isinstance(value, float) else str(value)).replace("|", r"\|").replace("\n", " ")
    return "\n".join("| " + " | ".join(map(cell, row)) + " |" for row in [headers, ["---"] * len(headers), *rows])

def report(path, title, sections):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"# {title}\n\n" + "\n\n".join(f"## {name}\n\n{body}" for name, body in sections) + "\n", encoding="utf-8")
