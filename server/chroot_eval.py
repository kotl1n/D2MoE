"""SWE-bench tests without Docker inside the official task image: chroot as root (throwaway sandbox),
bubblewrap without root and without network otherwise (own computer; needs only bwrap).

    python chroot_eval.py gold dense [--only N]   -> evallogs/<mode>/<instance_id>.log

Re-running it only does what has no log yet. Logs are graded locally with the harness code (grade.py).
"""
import json, os, shutil, signal, stat, subprocess, sys, tarfile, tempfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import patches

ROOT = Path(__file__).parent.resolve()
IS_ROOT = os.geteuid() == 0
ACCEPT = ", ".join(f"application/vnd.{t}" for t in (
    "docker.distribution.manifest.v2+json", "docker.distribution.manifest.list.v2+json",
    "oci.image.manifest.v1+json", "oci.image.index.v1+json"))
APPLY = ["git apply --verbose", "git apply --verbose --3way", "git apply --verbose --reject",
         "patch --batch --forward --fuzz=5 -p1 -i"]           # the harness's order


def registry(image):
    repo, tag = image.rsplit(":", 1)
    def get(path):
        for attempt in range(3):                           # Docker Hub tokens expire after a few minutes
            token = json.load(urllib.request.urlopen(
                f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull", timeout=60))["token"]
            req = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/{path}", headers={"Accept": ACCEPT})
            req.add_unredirected_header("Authorization", "Bearer " + token)    # the blob CDN must not get the token
            try:
                return urllib.request.urlopen(req, timeout=300)
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(5)

    manifest = json.load(get(f"manifests/{tag}"))
    if "manifests" in manifest:
        digest = next(m["digest"] for m in manifest["manifests"] if m["platform"]["architecture"] == "amd64")
        manifest = json.load(get(f"manifests/{digest}"))
    return manifest, get


def inside(root, rel):
    """`rel` with symlinked directories followed as they would be under chroot `root`."""
    parts, done, hops = list(Path(rel).parts), [], 0
    while parts:
        part = parts.pop(0)
        if part in ("/", "."):
            continue
        if part == "..":
            done = done[:-1]
            continue
        path = os.path.join(root, *done, part)
        if os.path.islink(path):
            hops += 1
            assert hops < 40, rel
            target = os.readlink(path)
            if target.startswith("/"):
                done = []
            parts = list(Path(target).parts) + parts
        else:
            done.append(part)
    return os.path.join(*done) if done else "."


def remove(path):
    if os.path.islink(path) or os.path.isfile(path) or (os.path.lexists(path) and not os.path.isdir(path)):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def safe_member(member, dest):
    member = tarfile.tar_filter(member, dest)          # refuses anything that would land outside dest
    return member.replace(mode=member.mode | 0o700) if member.isdir() else member   # deletable without root


def extract(stream, root):
    with tarfile.open(fileobj=stream, mode="r|*") as tar:
        for member in tar:
            if member.ischr() or member.isblk() or member.isfifo():
                continue
            parent, name = os.path.split(os.path.normpath(member.name.lstrip("/")))
            parent = inside(root, parent)
            folder = os.path.join(root, parent)
            if name == ".wh..wh..opq":
                for entry in os.listdir(folder) if os.path.isdir(folder) else []:
                    remove(os.path.join(folder, entry))
                continue
            if name.startswith(".wh."):
                remove(os.path.join(folder, name[4:]))
                continue
            member.name = os.path.normpath(os.path.join(parent, name))
            target = os.path.join(root, member.name)
            if not member.isdir() or os.path.islink(target):
                if member.name != ".":
                    remove(target)
            tar.extract(member, root, filter=safe_member)


def pull(image, root):
    manifest, get = registry(image)
    config = json.load(get(f"blobs/{manifest['config']['digest']}"))["config"]
    for layer in manifest["layers"]:
        with get(f"blobs/{layer['digest']}") as blob:
            extract(blob, root)
    if IS_ROOT:                                        # bwrap brings its own /dev and needs no network
        os.makedirs(f"{root}/dev/shm", exist_ok=True)
        for name, minor in (("null", 3), ("zero", 5), ("random", 8), ("urandom", 9)):
            remove(f"{root}/dev/{name}")
            os.mknod(f"{root}/dev/{name}", stat.S_IFCHR | 0o666, os.makedev(1, minor))
        os.chmod(f"{root}/dev/null", 0o666)
        shutil.copy("/etc/resolv.conf", f"{root}/{inside(root, 'etc/resolv.conf')}")
    env = dict(e.split("=", 1) for e in config.get("Env") or [])
    env.setdefault("HOME", "/root")
    return env


def chroot(root, env, cmd, timeout):
    """(exit code, combined output); the whole process group is killed on timeout."""
    with tempfile.TemporaryFile() as out:
        jail = [shutil.which("chroot") or "/usr/sbin/chroot", root] if IS_ROOT else [
            "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--uid", "0", "--gid", "0", "--die-with-parent",
            "--new-session", "--bind", root, "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/dev/shm"]
        p = subprocess.Popen(["/usr/bin/nice", *jail, "/bin/bash", "-c", cmd], env=env, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = p.wait(timeout)
        except subprocess.TimeoutExpired:
            code = None
        try:
            os.killpg(p.pid, signal.SIGKILL)               # stragglers of this run only
        except ProcessLookupError:
            pass
        p.wait()
        out.seek(0)
        return code, out.read().decode("utf-8", "replace")


def apply_patch(root, env, patch):
    Path(root, "tmp/patch.diff").write_text(patch)
    log = []
    for i, cmd in enumerate(APPLY):
        reset = "git checkout -- . ; git clean -fd ; " if i else ""
        code, out = chroot(root, env, f"cd /testbed && {reset}{cmd} /tmp/patch.diff", 120)
        log.append(out)
        if code == 0:
            return True, "".join(log)
    code, _ = chroot(root, env, "cd /testbed && git apply --check --reverse /tmp/patch.diff", 120)
    return code == 0, "".join(log)


def run_task(iid, spec, preds, modes):
    todo = {m: preds[m][iid] for m in modes
            if preds[m].get(iid) and not (ROOT / "evallogs" / m / f"{iid}.log").exists()}
    if not todo:
        return
    start = time.time()
    (ROOT / "work").mkdir(exist_ok=True)               # on disk: /tmp may be RAM
    with tempfile.TemporaryDirectory(prefix="swe-", dir=ROOT / "work") as work:
        root, pristine = f"{work}/root", f"{work}/testbed.orig"
        os.mkdir(root)
        env = pull(spec["image"], root)
        os.rename(f"{root}/testbed", pristine)
        for mode, patch in todo.items():
            shutil.rmtree(f"{root}/testbed", ignore_errors=True)
            subprocess.run(["cp", "-a", pristine, f"{root}/testbed"], check=True)
            applied, out = apply_patch(root, env, patch)
            if applied:
                Path(root, "eval.sh").write_text(spec["script"])
                code, out = chroot(root, env, "/bin/bash /eval.sh", 900)
                if code is None:
                    out += "\n\nTimeout error: 900 seconds exceeded."
            else:
                out = ">>>>> Patch Apply Failed\n" + out
            log = ROOT / "evallogs" / mode / f"{iid}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(out)
            print(f"TEST {mode} {iid} applied={applied} chars={len(out)} t={time.time() - start:.0f}s", flush=True)


def predictions(mode, tasks):
    if mode == "gold":
        return {t["instance_id"]: t["gold"] for t in tasks}
    out = ROOT / f"outputs_{mode}.json"
    if not out.exists():
        return {}
    replies, preds = json.loads(out.read_text()), {}
    for t in tasks:
        iid = t["instance_id"]
        if iid in replies:
            reply = replies[iid]["text"].split("to=user<|message|>")[-1]
            preds[iid] = patches.make_patch(reply, patches.files_of(t["text"]))[0]
    return preds


if __name__ == "__main__":
    args = sys.argv[1:]
    only = shard = None
    if "--shard" in args:
        i = args.index("--shard")
        shard, args = int(args[i + 1]), args[:i] + args[i + 2:]
    only = None
    if "--only" in args:
        i = args.index("--only")
        only, args = int(args[i + 1]), args[:i] + args[i + 2:]
    tasks = json.loads((ROOT / "tasks.json").read_text())[:only]
    replied = "--replied" in args                  # only tasks that already have a model reply
    args = [a for a in args if a != "--replied"]
    specs = json.loads((ROOT / "specs.json").read_text())
    preds = {m: predictions(m, tasks) for m in args}
    if replied:
        tasks = [t for t in tasks if any(t["instance_id"] in preds[m] for m in args if m != "gold")]
    if shard is not None:
        tasks = tasks[shard::8]
    lock = threading.Lock()

    def safe(t):
        try:
            run_task(t["instance_id"], specs[t["instance_id"]], preds, args)
        except Exception as e:                       # one broken image must not stop the rest
            with lock:
                print(f"TEST_ERROR {t['instance_id']} {type(e).__name__}: {e}", flush=True)

    with ThreadPoolExecutor(1) as pool:
        list(pool.map(safe, tasks))
    print("TEST_DONE", *args, flush=True)
