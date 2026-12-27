"""Time one pinned released build, topic branches, libjpeg and TurboJPEG."""

from collections import defaultdict
from itertools import permutations
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess

ROOT = Path.cwd()
SRC = ROOT / "experiments/codec"
TMP = Path(os.environ["RUNNER_TEMP"])
BASE = "bf20b835487d4ec8cc15b46aebf305b83a2da131"
GROUPS = {
    "alternate": (
        "bd229a9e7637784b7ae1785b140209f001454fd3",
        "decfast decfloat dec420 dec444 decprog",
    ),
    "nearest": (
        "d66dc7038b8d3c71092c1578546a062d7c258823",
        "decnear420 decnear420_rgba decnear420_565 decnear422 decnear422_rgba decnear422_565 decnear440 decnear411 dec420 dec422 decfast",
    ),
}
ROUNDS = 12
ITERS = 5


def build(tag, sha):
    dest = TMP / tag
    dest.mkdir()
    product = TMP / f"source-{tag}"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(product), sha], check=True
    )
    (dest / "Cargo.toml").write_text(
        '[package]\nname="codec_probe"\nversion="0.1.0"\nedition="2021"\n'
        f'[workspace]\n[dependencies]\nlibjpeg-turbo-rs={{path="../source-{tag}"}}\n'
        '[[bin]]\nname="codec_probe"\npath="consumer.rs"\n'
    )
    shutil.copyfile(SRC / "consumer.lock", dest / "Cargo.lock")
    shutil.copyfile(SRC / "consumer.rs", dest / "consumer.rs")
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--target-dir", str(dest / "out")],
        cwd=dest,
        check=True,
    )
    return dest / "out" / "release" / "codec_probe"


def compare(tag, base, choice, names, size, rounds=ROUNDS, iters=ITERS):
    scratch = TMP / f"{tag}-{size}"
    before = scratch / "before"
    after = scratch / "after"
    before.mkdir(parents=True)
    after.mkdir()
    programs = {"base": base, "rust": choice, "C": TMP / "reference"}

    def run(arm, export):
        is_c = arm == "C"
        args = [programs[arm], ",".join(names), str(1 if export else iters), size]
        env = dict(os.environ)
        if export:
            if is_c:
                args.append("save")
            else:
                env["OUTFILES"] = str(before if arm == "base" else after)
        result = subprocess.check_output(
            args, cwd=before if is_c else ROOT, env=env, text=True
        )
        values = {}
        for row in result.splitlines():
            name, best, mid, worst = row.split()
            assert 0 < float(best) <= float(mid) <= float(worst)
            values[name] = float(best)
        assert list(values) == names
        return values

    for arm in programs:
        run(arm, True)
    assert sorted(
        p.name for p in before.iterdir() if not p.name.startswith("c-")
    ) == sorted(p.name for p in after.iterdir())
    for p in after.iterdir():
        assert p.read_bytes() == (before / p.name).read_bytes(), (
            f"{tag} {size} Rust mismatch {p.name}"
        )
    for name in names:
        first = (before / name).read_bytes()
        reference = (before / f"c-{name}").read_bytes()
        assert first and reference
        if name.startswith("to_yuv420_"):
            # Both fixtures have even dimensions. Derive each expected plane
            # from libjpeg-turbo's full-resolution Y, Cb and Cr samples.
            full = (before / "c-to_yuv444_rgb").read_bytes()
            width, height = map(int, size.split("x"))
            area = width * height
            assert len(full) == 3 * area
            assert len(first) == len(reference) == 3 * area // 2
            assert first[:area] == reference[:area] == full[:area]
            pos = area
            for offset in (area, 2 * area):
                for y in range(0, height, 2):
                    for x in range(0, width, 2):
                        k = offset + y * width + x
                        total = (
                            full[k]
                            + full[k + 1]
                            + full[k + width]
                            + full[k + width + 1]
                        )
                        assert first[pos] == (total + 2) // 4, (name, "Rust", pos)
                        assert reference[pos] == (total + 1 + ((x // 2) & 1)) // 4, (
                            name,
                            "C",
                            pos,
                        )
                        pos += 1
            assert pos == len(first)
            print("verified independent 4:2:0 rounding", name, size)
        elif name == "decfloat":
            # Report the release-to-C difference on this CPU. Float rounding
            # depends on the C SIMD backend. On Apple M2 the maximum was 2
            # for 19 and 36 differing sample bytes on these two photos.
            # No tolerance for the candidate: it must match the release
            # above, including every location and delta relative to C.
            assert len(first) == len(reference)
            deltas = {
                i: x - y for i, (x, y) in enumerate(zip(first, reference)) if x != y
            }
            largest = max(map(abs, deltas.values()), default=0)
            print("release float vs C", size, "max", largest, "different", len(deltas))
            candidate = (after / name).read_bytes()
            assert deltas == {
                i: x - y for i, (x, y) in enumerate(zip(candidate, reference)) if x != y
            }
        elif first != reference:
            raise AssertionError(
                f"{name} {size} C mismatch {len(first)} vs {len(reference)}"
            )
    print("verified", tag, size, len(names), "Rust byte comparisons")
    if "decloss" in names:
        assert (before / "decloss").read_bytes() == (before / "rgb.in").read_bytes()
    if "dec16" in names:
        words = (before / "dec16").read_bytes()
        assert words[::2] == words[1::2] == (before / "rgb.in").read_bytes()
    # Each implementation occupies each slot equally often. All six
    # permutations also give every ordered pair equal representation.
    orders = tuple(permutations(programs))
    assert rounds % len(orders) == 0
    data = defaultdict(lambda: defaultdict(list))
    for i in range(rounds):
        for arm in orders[i % len(orders)]:
            values = run(arm, False)
            for key, value in values.items():
                data[key][arm].append(value)
            print("trial", tag, size, i, arm, " ".join(str(x) for x in values.values()))
    for name in names:
        by_arm = data[name]
        a, b, c = [median(by_arm[arm]) for arm in programs]
        wins = sum(y < x for x, y in zip(by_arm["base"], by_arm["rust"]))
        print(
            f"result {tag} {size} {name} {a:.1f} {b:.1f} {c:.1f} {(b / a - 1) * 100:+.1f}% {wins}/{rounds} {b / c:.3f}"
        )


def main():
    base = build("released", BASE)
    candidates = {tag: build(tag, sha) for tag, (sha, _) in GROUPS.items()}
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    print("timing core", core)
    for tag, (_, cases) in GROUPS.items():
        for size in ("640x480", "1920x1080"):
            compare(tag, base, candidates[tag], cases.split(), size)


if __name__ == "__main__":
    main()
