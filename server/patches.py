"""Turn model replies (SEARCH/REPLACE blocks) into unified diffs for the SWE-bench harness.

    python patches.py check                      # can the gold patches be applied to the rebuilt files?
    python patches.py build outputs_<mode>.json  # -> preds_<mode>.jsonl
"""
import difflib, json, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).parent


def files_of(text):
    """File contents as shown in the oracle prompt ('<line number> <line>')."""
    out = {}
    for path, body in re.findall(r"\[start of ([^\]\n]+)\]\n(.*?)\n\[end of \1\]", text, re.S):
        # the prompt numbers content.split("\n"), so joining restores the file exactly
        out[path] = "\n".join(re.sub(r"^\d+ ?", "", ln, count=1) for ln in body.split("\n"))
    return out


BLOCK = re.compile(r"<{5,} *SEARCH *([^\n]*)\n(.*?)\n?={5,} *\n(.*?)\n?>{5,} *REPLACE", re.S)


def locate(old, search):
    """Span of `search` in `old`: exact first, then ignoring trailing whitespace and then indentation."""
    i = old.find(search)
    if i >= 0:
        return i, i + len(search)
    lines, want = old.splitlines(True), search.splitlines()
    for norm in (str.rstrip, str.strip):
        w = [norm(x) for x in want]
        for s in range(len(lines) - len(w) + 1):
            if [norm(x.rstrip("\n")) for x in lines[s:s + len(w)]] == w:
                a = sum(map(len, lines[:s]))
                return a, a + len("".join(lines[s:s + len(w)]).rstrip("\n"))
    return None


def make_patch(reply, files):
    """(patch, number of edit blocks, number that did not match)."""
    new, blocks, failed = dict(files), 0, 0
    prev_end = 0
    for m in BLOCK.finditer(reply):
        blocks += 1
        path = m.group(1).strip().strip("`* ")
        if not path:                                  # path written on the line above the block
            head = [x.strip().strip("`*: ") for x in reply[prev_end:m.start()].split("\n")]
            head = [x for x in head if x and not x.startswith("```")]
            path = head[-1] if head else ""
        prev_end = m.end()
        path = re.sub(r"^[ab]/", "", path)
        if path not in new:
            match = [p for p in new if p.endswith("/" + path) or path.endswith("/" + p)]
            if len(match) == 1:
                path = match[0]
        search, repl = m.group(2), m.group(3)
        if not search.strip() and path and path not in new:
            new[path] = repl + "\n"
            continue
        span = locate(new[path], search) if path in new and search.strip() else None
        if span is None:
            failed += 1
            continue
        new[path] = new[path][:span[0]] + repl + new[path][span[1]:]
    diff = ""
    for p, text in new.items():
        if text != files.get(p):
            body = difflib.unified_diff(files.get(p, "").splitlines(True), text.splitlines(True),
                                        f"a/{p}" if p in files else "/dev/null", f"b/{p}")
            body = "".join(x if x.endswith("\n") else x + "\n\\ No newline at end of file\n" for x in body)
            diff += f"diff --git a/{p} b/{p}\n" + ("new file mode 100644\n" if p not in files else "") + body
    if not blocks:                                    # the model answered with a diff instead
        d = re.search(r"<patch>\n(.*?)</patch>", reply, re.S) or re.search(r"```(?:diff|patch)\n(.*?)```", reply, re.S)
        diff = d.group(1) if d else ""
    return diff, blocks, failed


def check(tasks):
    ok = 0
    for t in tasks:
        with tempfile.TemporaryDirectory() as d:
            for p, text in files_of(t["text"]).items():
                f = Path(d, p)
                assert f.resolve().is_relative_to(Path(d).resolve())
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(text)
            r = subprocess.run(["patch", "-p1", "--batch", "--dry-run"], input=t["gold"], text=True, cwd=d,
                               capture_output=True)
            ok += r.returncode == 0
            if r.returncode:
                print(t["instance_id"], r.stdout.strip()[:300])
    print(f"gold patch applies to rebuilt files: {ok}/{len(tasks)}")


def build(tasks, outputs):
    mode = Path(outputs).stem.removeprefix("outputs_")
    replies = json.loads(Path(outputs).read_text())
    stats = dict(tasks=0, with_patch=0, blocks=0, unmatched_blocks=0)
    with open(Path(outputs).with_name(f"preds_{mode}.jsonl"), "w") as f:
        for t in tasks:
            if t["instance_id"] not in replies:
                continue
            reply = replies[t["instance_id"]]["text"].split("to=user<|message|>")[-1]
            patch, blocks, failed = make_patch(reply, files_of(t["text"]))
            stats["tasks"] += 1
            stats["with_patch"] += bool(patch)
            stats["blocks"] += blocks
            stats["unmatched_blocks"] += failed
            f.write(json.dumps({"instance_id": t["instance_id"], "model_name_or_path": mode,
                                "model_patch": patch}) + "\n")
    print(mode, stats)


if __name__ == "__main__":
    tasks = json.loads((HERE / "tasks.json").read_text())
    check(tasks) if sys.argv[1] == "check" else build(tasks, sys.argv[2])
