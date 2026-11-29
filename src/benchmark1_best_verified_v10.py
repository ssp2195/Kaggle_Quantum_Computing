"""Rebuild the verified relative-folded ANF candidate, checking exact KMB bytes."""
import argparse
import hashlib
from pathlib import Path
from .benchmark1_relative_folded import CANDIDATES, native_build

EXPECTED_SHA256 = "c5760d8f11b5744eb336f4b1df5a79ec0dd10afb3f3e40b7dd3022dad54b6ef0"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out/best_verified_v10.kmb"))
    args = parser.parse_args()
    circuit, stats = native_build(CANDIDATES[9], schedule="joint", rom_mode="anf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    circuit.to_file(args.output, format="kmb")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"KMB hash mismatch: {digest}")
    print(stats)
    print(digest)

if __name__ == "__main__":
    main()
