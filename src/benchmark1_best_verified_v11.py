"""Rebuild v11 with exact KMB hash check."""
import argparse
import hashlib
from pathlib import Path
from .benchmark1_bounded_row import CANDIDATES, native_build
EXPECTED_SHA256 = "0678ed778b0b84fa8a4201b47500608bbe4f41d077307a35ffca887bc61ddae8"
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("out/best_verified_v11.kmb"))
    args = p.parse_args()
    circuit, stats = native_build(CANDIDATES[9], schedule="joint", rom_mode="anf", row_mode="and_row", orientation=0, row_budget=10, row_policy=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    circuit.to_file(args.output, format="kmb")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"KMB hash mismatch: {digest}")
    print(stats)
    print(digest)
if __name__ == "__main__":
    main()
