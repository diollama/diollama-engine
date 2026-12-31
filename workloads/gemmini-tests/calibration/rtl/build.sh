#!/bin/bash
set -euo pipefail
[[ $# == 1 && $(uname -sm) == 'Darwin arm64' ]] || exit 2
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../../../.." && pwd -P)
mkdir -p "$1"
cd "$1"
dest=$(pwd -P)
if [[ -n $(ls -A) || $dest =~ [[:space:]] ]]; then
    echo "Need an empty destination without whitespace" >&2
    exit 2
fi
mkdir bin
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
export PATH="$dest/bin:$JAVA_HOME/bin:/opt/homebrew/opt/make/libexec/gnubin:/opt/homebrew/opt/gnu-sed/libexec/gnubin:/opt/homebrew/opt/coreutils/libexec/gnubin:/opt/homebrew/opt/findutils/libexec/gnubin:$PATH"
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0
lock=$here/sources.lock
chip=$dest/chipyard
spike=$chip/toolchains/riscv-tools/riscv-isa-sim
check() { printf '%s  %s\n' "$1" "$2" | shasum -a 256 -c -; }
patch_tree() {
    git -C "$1" apply --check "$2"
    git -C "$1" apply "$2"
}

while read -r kind sha path extra; do
    case $kind in
        tool) check "$sha" "$(command -v "$path")" ;;
        recipe) check "$sha" "$repo/$path" ;;
        root)
            git init -q "$chip"
            timeout -k 30s 5m git -C "$chip" fetch -q --depth=1 "$path" "$sha"
            git -C "$chip" checkout -q --detach "$sha"
            ;;
        archive)
            curl -fsSL --max-time 180 "$path" -o "${path##*/}"
            check "$sha" "${path##*/}"
            ;;
    esac
done < "$lock"
tar xf circt-bin-macos-11.tar.gz bin/firtool
tar xf zstd-1.5.2-ha9df2e0_3.tar.bz2 lib/libzstd.1.dylib lib/libzstd.1.5.2.dylib
# Keep the x86-64 library private to firtool, including under macOS system shells.
mv bin/firtool firtool.real
printf '#!/bin/bash\nDYLD_LIBRARY_PATH="%s/lib" exec "%s/firtool.real" "$@"\n' "$dest" "$dest" > bin/firtool
chmod +x bin/firtool
firtool --version

links=($(awk '$1=="link" {print $3}' "$lock"))
timeout -k 30s 15m git -C "$chip" submodule update --init --depth=1 --jobs=6 -- "${links[@]}"
while read -r kind sha path extra; do
    case $kind in
        link) [[ $(git -C "$chip/$path" rev-parse HEAD) == "$sha" ]] ;;
        nested)
            timeout -k 30s 5m git -C "$chip/$path" submodule update --init --depth=1 -- "$extra"
            [[ $(git -C "$chip/$path/$extra" rev-parse HEAD) == "$sha" ]]
            ;;
        original) [[ $(git -C "$chip/$path" rev-parse "HEAD:$extra") == "$sha" ]] ;;
        mirror)
            git init -q rocc
            timeout -k 30s 5m git -C rocc fetch -q --depth=1 "$path" "$sha"
            git -C rocc checkout -q --detach "$sha"
            mkdir -p tests/rocc-software/src
            cp rocc/src/xcustom.h tests/rocc-software/src/
            cp rocc/LICENSE tests/rocc-software/
            ;;
        header) check "$sha" "tests/$path" ;;
        input) check "$sha" "$chip/$path" ;;
    esac
done < "$lock"
patch_tree "$chip" "$here/patches/targetutils.diff"
patch_tree "$spike" "$here/patches/fesvr.diff"
cp "$here/SocmCalibConfigs.scala" "$chip/generators/chipyard/src/main/scala/config/"
(cd "$here" && shasum -a 256 sources.lock SocmCalibConfigs.scala patches/*) > inputs.sha256

# Keep the program tree separate from Gemmini's generated headers.
tests=$chip/generators/gemmini/software/gemmini-rocc-tests
tar -C "$tests" --exclude=.git -cf - bareMetalC riscv-tests | tar -C tests -xf -
sed "s/@SP29@$/$(printf '%29s' '')/;s/@SP1@$/ /" "$here/patches/program.diff.in" > program.diff
program=bareMetalC/tiled_matmul_ws_full_C.c
[[ $(git hash-object "tests/$program") == "$(awk '$1=="program"{print $2}' "$lock")" ]]
(cd tests && export GIT_CEILING_DIRECTORIES=$dest && git apply --check ../program.diff && git apply ../program.diff)
[[ $(git hash-object "tests/$program") == "$(awk '$1=="historical"{print $2}' "$lock")" ]]

export RISCV=$dest/riscv
mkdir -p spike "$RISCV/include/"{fesvr,riscv,softfloat} "$RISCV/lib"
(
    cd spike
    "$spike/configure" --prefix="$RISCV"
    make -j8 libfesvr.a
    cp libfesvr.a "$RISCV/lib/"
    cp "$spike"/fesvr/*.h config.h "$RISCV/include/fesvr/"
    cp "$spike"/riscv/{cfg,decode}.h "$RISCV/include/riscv/"
    cp "$spike/softfloat/softfloat_types.h" "$RISCV/include/softfloat/"
)
printf '[repositories]\ncentral: https://repo.maven.apache.org/maven2/\n' > repositories
export COURSIER_CACHE=$dest/coursier
# sbt's local socket must fit macOS sockaddr_un even for long DEST paths.
jtmp=$(mktemp -d /tmp/rcc.XXXXXXXX)
trap 'rm -rf "$jtmp"' EXIT
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=8 -Xmx12G -Xss8M -Djava.io.tmpdir=$jtmp"
export SBT_OPTS="-Dsbt.ivy.home=$dest/ivy -Dsbt.global.base=$dest/global -Dsbt.boot.directory=$dest/boot -Dsbt.override.build.repos=true -Dsbt.repository.config=$dest/repositories -Dsbt.supershell=false"
for target in default debug; do
    timeout -k 30s 90m make -j8 -C "$chip/sims/verilator" CONFIG=SocmGemminiCalib1GHzConfig \
        PLATFORM_OPTS=--assert VERILATOR_THREADS=1 CLOCK_PERIOD=1.0 "$target" </dev/null 2>&1 | tee "$target.log"
done
