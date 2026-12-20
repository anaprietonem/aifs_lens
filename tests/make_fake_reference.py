"""Make tests/data/fake_notebook_reference.npz again, from the current functions.

Only after an intended change of a calculation, when
test_diagnostics_fake_model.py fails for that reason. The present file holds
the numbers of the notebook code (before the conversion to functions); after
this script it holds the numbers of the current code, so check the changed
values first::

    python tests/make_fake_reference.py --diff     # which values change, and by how much
    python tests/make_fake_reference.py --write    # write the new reference
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import numpy as np  # noqa: E402

import fake_aifs  # noqa: E402
from test_diagnostics_fake_model import COMPARE, REFERENCE  # noqa: E402


def current_values() -> list:
    import aifs_jlens.models.loader
    from aifs_jlens.run import runner
    from aifs_jlens.run.pipeline import to_numpy

    with tempfile.TemporaryDirectory() as tmp:
        cache, ckpt = fake_aifs.write_inputs(Path(tmp))
        model = fake_aifs.FakeAIFS().eval()
        aifs_jlens.models.loader.load_aifs_checkpoint = lambda *a, **k: model
        exposed = {}
        runner.run_date(runner.parse_date(fake_aifs.DATE), Path(tmp) / "runs", cache_dir=cache,
                        options={"ckpt": str(ckpt), "download_analyses": False}, expose=exposed)
        values = exposed["values"]
        return [to_numpy(get(values[key])) for key, get, _ in COMPARE]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--diff", action="store_true", help="Print the values that differ from the reference.")
    g.add_argument("--write", action="store_true", help="Write the new reference file.")
    args = p.parse_args()

    new = current_values()
    if args.diff:
        ref = np.load(REFERENCE)
        meta = json.loads(str(ref["meta"]))
        n = 0
        for i, ((key, _, expr), m, v) in enumerate(zip(COMPARE, meta, new)):
            if m["kind"] == "repr":
                if repr(v) != m["repr"]:
                    n += 1
                    print(f"{key:36s} {expr[:50]:50s} {m['repr'][:30]} -> {repr(v)[:30]}")
                continue
            a, b = np.asarray(v, dtype=np.float64), ref[f"v{i}"].astype(np.float64)
            if a.shape != b.shape:
                n += 1
                print(f"{key:36s} {expr[:50]:50s} shape {b.shape} -> {a.shape}")
            elif not np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True):
                n += 1
                d = np.nanmax(np.abs(a - b))
                print(f"{key:36s} {expr[:50]:50s} max |difference| {d:.3g}")
        print(f"{n} of {len(COMPARE)} values differ")
        return

    arrays, meta = {}, []
    for i, ((key, _, expr), v) in enumerate(zip(COMPARE, new)):
        try:
            arrays[f"v{i}"] = np.asarray(v, dtype=np.float64).astype(np.float32)
            meta.append({"step": key, "value": expr, "kind": "array"})
        except (TypeError, ValueError):
            meta.append({"step": key, "value": expr, "kind": "repr", "repr": repr(v)})
    np.savez_compressed(REFERENCE, meta=np.array(json.dumps(meta)), **arrays)
    print(f"wrote {REFERENCE} ({len(meta)} values)")


if __name__ == "__main__":
    main()
