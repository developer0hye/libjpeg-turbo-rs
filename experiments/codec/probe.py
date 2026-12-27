"""Time one pinned released build, the named topic branches and TurboJPEG."""

from collections import defaultdict
import os
import resource
from pathlib import Path
import shutil
from statistics import median
import subprocess

ROOT = Path.cwd()
SRC = ROOT / "experiments/codec"
TMP = Path(os.environ["RUNNER_TEMP"])
BASE = "bf20b835487d4ec8cc15b46aebf305b83a2da131"
CANDIDATE = "c6da5240b813bf4f49d5c0e832692dbe908bbda4"
CASES = "enc420 encopt encopt440 encopt411 encopt420fast encopt420q100 encopt444q100 enc444 enc422"
GROUPS = {
    name: (CANDIDATE, CASES)
    for name in ("mask", "prefix", "packed", "prefix_packed", "prefix_direct")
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
    if sha == CANDIDATE:
        huff = product / "src/encode/huff_opt.rs"
        source = huff.read_text()
        a = source.index("#[inline]\nfn ac_bitmap(")
        b = source.index("/// Gather AC symbol", a)
        huff.write_text(source[:a] + (SRC / "x86_mask.rs").read_text() + source[b:])
        if tag.startswith("prefix"):
            subprocess.run(
                ["git", "apply", "--unidiff-zero", str(SRC / "prefixed.patch")],
                cwd=product,
                check=True,
            )
        if tag.endswith(("packed", "direct")):
            encoder = product / "src/encode/huffman_encode.rs"
            source = encoder.read_text()
            a = source.index(
                "        let mut bitmap: u64 = 0;",
                source.index("unsafe fn encode_ac_x86_64_body("),
            )
            b = source.index("        if bitmap == 0 {", a)
            replacement = (SRC / "packed_mask.rs").read_text()
            source = source[:a] + replacement + source[b:]
            if tag.endswith("direct"):
                # Inline both walks into the same selected BMI feature tier.
                needle = "unsafe fn encode_ac_sparse_lsb("
                assert source.count(needle) == 1
                source = source.replace(needle, "#[inline(always)]\n" + needle, 1)
                # The compiler eliminates the unused corrected stores.
                source = source.replace(
                    "encode_ac_corrected_lsb(pb, fb, buf, &t, bitmap, ac_table);",
                    "encode_ac_sparse_lsb(pb, fb, buf, coeffs_zigzag, bitmap, ac_table);",
                    1,
                )
            encoder.write_text(source)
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
    scratch = TMP / f"{tag}-{size}-{names[0]}"
    before = scratch / "before"
    before.mkdir(parents=True)
    programs = {"base": base, **choice, "C": TMP / "reference"}

    def run(arm, export, trial=None):
        is_c = arm == "C"
        args = [programs[arm], ",".join(names), str(1 if export else iters), size]
        env = dict(os.environ)
        if export:
            if is_c:
                args.append("save")
            else:
                env["OUTFILES"] = str(before if arm == "base" else scratch / arm)
        start = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt
        result = subprocess.check_output(
            args, cwd=before if is_c else ROOT, env=env, text=True
        )
        if not export:
            print(
                "process_minor_faults",
                tag,
                size,
                args[1],
                trial,
                arm,
                resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt - start,
            )
        values = {}
        for row in result.splitlines():
            name, best, mid, worst = row.split()
            assert 0 < float(best) <= float(mid) <= float(worst)
            values[name] = float(best)
        assert list(values) == names
        return values

    run("base", True)
    for arm in choice:
        after = scratch / arm
        after.mkdir()
        run(arm, True)
        assert sorted(p.name for p in before.iterdir()) == sorted(
            p.name for p in after.iterdir()
        )
        for p in after.iterdir():
            assert p.read_bytes() == (before / p.name).read_bytes(), (
                f"{arm} {size} Rust mismatch {p.name}"
            )
    run("C", True)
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
        elif first != reference:
            raise AssertionError(
                f"{name} {size} C mismatch {len(first)} vs {len(reference)}"
            )
    print("verified", tag, size, len(names) * len(choice), "Rust byte comparisons")
    data = defaultdict(lambda: defaultdict(list))
    for i in range(rounds):
        order = list(programs)
        shift = (i // 2) % len(order)
        order = order[shift:] + order[:shift]
        for arm in order if i % 2 == 0 else reversed(order):
            values = run(arm, False, i)
            for key, value in values.items():
                data[key][arm].append(value)
            print(
                "trial",
                tag,
                size,
                ",".join(names),
                i,
                arm,
                " ".join(str(x) for x in values.values()),
            )
    for name in names:
        by_arm = data[name]
        a, c = median(by_arm["base"]), median(by_arm["C"])
        for arm in choice:
            b = median(by_arm[arm])
            wins = sum(y < x for x, y in zip(by_arm["base"], by_arm[arm]))
            previous = median(by_arm["mask"])
            paired = sum(y < x for x, y in zip(by_arm["mask"], by_arm[arm]))
            print(
                f"vs_mask {tag} {arm} {size} {name} {previous:.1f} {b:.1f} {(b / previous - 1) * 100:+.1f}% {paired}/{rounds}"
            )
            print(
                f"result {tag} {arm} {size} {name} {a:.1f} {b:.1f} {c:.1f} {(b / a - 1) * 100:+.1f}% {wins}/{rounds} {b / c:.3f}"
            )


def main():
    base = build("released", BASE)
    candidates = {tag: build(tag, sha) for tag, (sha, _) in GROUPS.items()}
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    print("timing core", core)
    for size in ("640x480", "1920x1080"):
        compare("mixed", base, candidates, CASES.split(), size)
        if size == "1920x1080":
            for name in ["encopt420q100", "encopt", "enc420"]:
                compare("isolated", base, candidates, [name], size, rounds=10, iters=5)


if __name__ == "__main__":
    main()
