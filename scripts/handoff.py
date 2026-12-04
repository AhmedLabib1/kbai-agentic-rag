"""Write a standalone Markdown handoff for one active member branch."""
import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def find_role(roles, requested):
    if requested:
        key = requested.zfill(2)
        return next((r for r in roles if r["member"] == key or r["branch"] == requested), None)
    try:
        branch = subprocess.run(
            ["git", "-C", str(ROOT), "branch", "--show-current"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        branch = ""
    return next((r for r in roles if r["branch"] == branch), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("member", nargs="?", help="01–08, optional on an active member branch")
    role = find_role(json.loads((ROOT / "docs/roles.json").read_text(encoding="utf-8")),
                     parser.parse_args().member)
    if not role:
        parser.error("Supply the member number (01–08), or check out a member branch.")
    paths = ["README.md", "AGENTS.md", role["guide"], "docs/CONTRACTS.md", "kbai/contracts.py",
             "kbai/services.py", "kbai/base.py", "kbai/validation.py", "kbai/tools.py",
             "examples/knowledge_turn.json", "examples/edge_cases.json",
             "tests/examples.py", *role["paths"]]
    sections = [f'# Branch handoff · {role["branch"]}\n\nPR target: main.\n']
    for relative in paths:
        path = ROOT / relative
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for file in files:
            if not file.is_file() or file.suffix not in {".py", ".md", ".json"}:
                continue
            language = {".py": "python", ".json": "json", ".md": "markdown"}[file.suffix]
            content = file.read_text(encoding="utf-8")
            # The source Markdown can itself contain fenced code.
            fence = "`" * max(4, max((len(s) for s in re.findall(r"`+", content)), default=0) + 1)
            sections.append(f'## {file.relative_to(ROOT).as_posix()}\n\n{fence}{language}\n{content}\n{fence}\n')
    output = ROOT / ".local" / f'handoff-member-{role["member"]}.md'
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n".join(sections), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
