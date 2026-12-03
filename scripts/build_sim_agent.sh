#!/usr/bin/env bash
set -euo pipefail

# Keep the Ubuntu compiler and library search independent of an active Conda environment.
export PATH=/usr/bin:/bin
unset CMAKE_PREFIX_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH

workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ros_prefix="$(cd -- "$(dirname -- "${ROS_SETUP:-/opt/ros/humble/setup.bash}")" && pwd)"
dependencies="$workspace/build/sim-deps"
tag=v2.4.2
commit=57d086216d01ec43121845d385894a25987f8a2c
source_dir="$dependencies/xrce-agent-$tag-src"
build_dir="$dependencies/xrce-agent-$tag-build"
prefix="$dependencies/xrce-agent-$tag"

if [[ ! -r "$ros_prefix/setup.bash" || ! -d "$ros_prefix/share/fastrtps" || ! -d "$ros_prefix/share/fastcdr" ]]; then
    echo "Humble Fast DDS and Fast CDR development packages are required in $ros_prefix." >&2
    exit 1
fi

mkdir -p -- "$dependencies"
if [[ ! -d "$source_dir/.git" ]]; then
    git clone --depth 1 --branch "$tag" https://github.com/eProsima/Micro-XRCE-DDS-Agent.git "$source_dir"
fi
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$commit" || -n "$(git -C "$source_dir" status --porcelain)" ]]; then
    echo "Expected a clean Agent $tag checkout at $commit in $source_dir." >&2
    exit 1
fi

cmake -S "$source_dir" -B "$build_dir" -Ufmt_DIR -Uspdlog_DIR \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_INSTALL_RPATH="\$ORIGIN/../lib;$ros_prefix/lib" \
    -DCMAKE_PREFIX_PATH="$ros_prefix" \
    -DUAGENT_SUPERBUILD=OFF \
    -DUAGENT_USE_SYSTEM_FASTDDS=ON \
    -DUAGENT_USE_SYSTEM_FASTCDR=ON \
    -DUAGENT_USE_SYSTEM_LOGGER=ON \
    -DUAGENT_CED_PROFILE=OFF \
    -DUAGENT_P2P_PROFILE=OFF \
    -DUAGENT_SOCKETCAN_PROFILE=OFF
cmake --build "$build_dir" --parallel "${BUILD_JOBS:-2}"
cmake --install "$build_dir"
