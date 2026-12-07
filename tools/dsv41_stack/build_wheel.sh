#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
assets=$(realpath "${1:?directory containing pinned source archives}")
out=$(realpath -m "${2:?output wheel directory}")
cd "$(dirname "$0")/../.."
root=$PWD
git diff --exit-code HEAD
if [[ -n ${CATLASS_REPO:-} ]]; then
    catlass_dir=csrc/third_party/catlass
    catlass_sha=$(git rev-parse "HEAD:$catlass_dir")
    git -C "$CATLASS_REPO" cat-file -e "$catlass_sha^{commit}"
    git clone --local --no-hardlinks --no-checkout "$CATLASS_REPO" "$catlass_dir"
    git -C "$catlass_dir" checkout --detach "$catlass_sha"
    [[ $(git -C "$catlass_dir" rev-parse HEAD) == "$catlass_sha" ]]
fi
if [[ -n ${CANN_THIRD_PARTY_DIR:-} ]]; then
    # These are the packaging dependencies of the matching CANN image.
    # The custom operators and the framework extensions are built below.
    for dependency in abseil-cpp ascend_protobuf json makeself pkg; do
        test -d "$CANN_THIRD_PARTY_DIR/$dependency"
        cp -a "$CANN_THIRD_PARTY_DIR/$dependency" csrc/third_party/
    done
fi
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
export SOC_VERSION=${SOC_VERSION:-ascend950dt_9582}
export MAX_JOBS=${MAX_JOBS:-12} CMAKE_BUILD_PARALLEL_LEVEL=${MAX_JOBS:-12}
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/$(uname -m)-linux/devlib"
if [[ ! -r /usr/include/libelf.h || ! -r /usr/lib64/libdw.so ]]; then
    rpm_manifest="$root/tools/dsv41_stack/openeuler-24.03-sp4-aarch64.sha256"
    (cd "$assets" && sha256sum -c "$rpm_manifest")
    packages=()
    while read -r digest filename; do
        packages+=("$assets/$filename")
    done < "$rpm_manifest"
    rpm -Uvh --test "${packages[@]}"
    rpm -Uvh "${packages[@]}"
fi

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
for project in deepgemm flashmla deepinfer deepselect deep-jit magic_enum; do
    mkdir "$scratch/$project"
    tar -xzf "$assets/$project.tar.gz" --strip-components=1 -C "$scratch/$project"
done
for module in deep-jit magic_enum; do
    mkdir -p "$scratch/deepgemm/third-party/$module"
    cp -a "$scratch/$module/." "$scratch/deepgemm/third-party/$module/"
done
export DEEPGEMM_SRC_DIR="$scratch/deepgemm"
export FETCHCONTENT_SOURCE_DIR_FLASHMLA="$scratch/flashmla"
export FETCHCONTENT_SOURCE_DIR_DEEPINFER="$scratch/deepinfer"
export FETCHCONTENT_SOURCE_DIR_DEEPSELECT="$scratch/deepselect"

mkdir -p "$out"
python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$out" "$root"
shopt -s nullglob
wheels=("$out"/vllm_ascend-*.whl)
[[ ${#wheels[@]} == 1 ]]
python3 -I -S tools/deepgemm/verify_install.py --wheel "${wheels[0]}"
python3 tools/flashmla/verify_install.py --wheel "${wheels[0]}"
git rev-parse HEAD > "$out/source-commit.txt"
(cd "$out" && sha256sum "$(basename "${wheels[0]}")" > SHA256SUMS)
git diff --exit-code HEAD
