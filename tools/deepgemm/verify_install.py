# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the files required by the bundled DeepGEMM package."""

import argparse
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from zipfile import ZipFile

PACKAGE_PATH = Path("vllm_ascend/third_party/deep_gemm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--artifacts-only", type=Path, metavar="PACKAGE_DIR", help="Check staged package files")
    modes.add_argument("--wheel", type=Path, help="Check the packaged files in a wheel")
    parser.add_argument(
        "--projection-api",
        action="store_true",
        help="Check that the compiled extension contains the FlashMLA projection cache interface",
    )
    args = parser.parse_args()

    if args.wheel is not None:
        location = args.wheel
        prefix = f"{PACKAGE_PATH.as_posix()}/"
        with ZipFile(location) as wheel:
            files = {name.removeprefix(prefix) for name in wheel.namelist() if name.startswith(prefix)}
    else:
        location = args.artifacts_only or Path(__file__).resolve().parents[2] / PACKAGE_PATH
        files = {file.relative_to(location).as_posix() for file in location.rglob("*") if file.is_file()}

    extension = next((f"_C{suffix}" for suffix in EXTENSION_SUFFIXES if f"_C{suffix}" in files), None)
    if extension is None:
        raise RuntimeError(f"Missing bundled DeepGEMM native extension in {location}")
    for header in ("mega_mhc.hpp", "fp8_gemm.hpp"):
        if f"include/deep_gemm/{header}" not in files:
            raise RuntimeError(f"Missing DeepGEMM JIT header {header} in {location}")

    if args.projection_api:
        if args.wheel is not None:
            with ZipFile(location) as wheel:
                binary = wheel.read(f"{PACKAGE_PATH.as_posix()}/{extension}")
        else:
            binary = (location / extension).read_bytes()
        for symbol in (b"set_projection_cache_only", b"ProjectionCacheMiss"):
            if symbol not in binary:
                raise RuntimeError(f"Missing DeepGEMM projection interface {symbol.decode()} in {location}")
    print(f"Verified bundled DeepGEMM files in {location}")


if __name__ == "__main__":
    main()
