#!/usr/bin/env bash
set -Eeuo pipefail

# Gazebo, Humble and PX4 use the Ubuntu toolchain and libraries.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONHOME PYTHONPATH LD_LIBRARY_PATH
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH PKG_CONFIG_PATH

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${SESSION:-uav_sim}"
PX4_DIR="${PX4_DIR:-}"
WS_DIR="${WS_DIR:-$(dirname -- "$SCRIPT_DIR")}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
ROS_PYTHON="${ROS_PYTHON:-/usr/bin/python3}"
PX4_TARGET="${PX4_TARGET:-px4_sitl gz_x500_depth}"
AGENT_PORT="${AGENT_PORT:-8888}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
SITL_INSTANCE="${SITL_INSTANCE:-0}"
SIM_READY_TIMEOUT="${SIM_READY_TIMEOUT:-120}"
AGENT_DELAY="${AGENT_DELAY:-0}"
BRIDGE_DELAY="${BRIDGE_DELAY:-0}"
DETECT_DELAY="${DETECT_DELAY:-0}"
CONTROL_DELAY="${CONTROL_DELAY:-0}"

PROFILE=legacy
DETECT_SHOW_IMAGE="${DETECT_SHOW_IMAGE:-true}"
DETECT_ARGS="${DETECT_ARGS:-}"
CONTROL_ARGS="${CONTROL_ARGS:-}"
CONTROL_HEADLESS="${CONTROL_HEADLESS:-false}"
DETECT_NODE_NAME="${DETECT_NODE_NAME:-/yolov5_ros2}"
CONTROL_NODE_NAME="${CONTROL_NODE_NAME:-/offboard_control_takeoff_and_land}"
GAZEBO_HEADLESS=false
TRANSPORT_ONLY=false
ATTACH_AFTER_START=true
RESTART_EXISTING=false

usage() {
    cat <<'USAGE'
Usage:
  scripts/sim_stack.sh [start|restart] [options]
  scripts/sim_stack.sh stop|attach|status [--session NAME]

Options:
  --profile legacy|jetson     Use the existing simulation or Jetson logic profile (default: legacy).
  --transport-only            Check PX4, Agent and camera data without starting the application nodes.
  --no-attach                 Keep the tmux session running in the background.
  --restart-existing          Stop the named session before starting.
  --session NAME              tmux session name (default: uav_sim).
  --px4-dir DIR               PX4 source directory.
  --ws-dir DIR                ROS 2 workspace directory.
  --gazebo-headless           Do not open the Gazebo GUI.
  --detect-show-image BOOL    true/false (default: true).
  --control-headless          Disable the control node's OpenCV windows.
  --detect-args "ARGS"        Extra detector ROS arguments.
  --control-args "ARGS"       Extra control arguments.

Environment overrides:
  PX4_TARGET, AGENT_PORT, XRCE_AGENT_BIN, ROS_DOMAIN_ID, SITL_INSTANCE, SIM_READY_TIMEOUT
  ROS_SETUP, ROS_PYTHON, WS_INSTALL_SETUP, ROS_GZ_HARMONIC_PREFIX
  AGENT_DELAY, BRIDGE_DELAY, DETECT_DELAY, CONTROL_DELAY
  DETECT_NODE_NAME, CONTROL_NODE_NAME (when remapping node names)

Example:
  scripts/sim_stack.sh start --profile jetson --transport-only --gazebo-headless --no-attach
USAGE
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

quote() {
    printf '%q' "$1"
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

validate_agent() {
    local libraries agent_library versioned_name
    libraries="$(
        set +u
        # shellcheck disable=SC1090
        source "$ROS_SETUP" || exit
        ldd "$AGENT_BIN"
    )" || \
        die "Cannot inspect the Agent at $AGENT_BIN. Use scripts/build_sim_agent.sh to build v2.4.2."
    [[ "$libraries" != *'not found'* ]] || die "Agent has unresolved libraries: $AGENT_BIN"
    agent_library="$(sed -nE 's/^[[:space:]]*libmicroxrcedds_agent\.so\.2\.4 => (.*) \(0x[[:xdigit:]]+\)$/\1/p' <<< "$libraries")"
    [[ -n "$agent_library" ]] || \
        die "Incompatible Agent at $AGENT_BIN. PX4 v1.17 with Humble requires Agent v2.4.2 (libmicroxrcedds_agent.so.2.4)."
    versioned_name="$(realpath -- "$agent_library")"
    if [[ "$versioned_name" =~ \.so\.2\.4\.[0-9]+$ && "$versioned_name" != *.so.2.4.2 ]]; then
        die "Incompatible Agent library $versioned_name. Expected Agent v2.4.2."
    fi
}

session_exists() {
    tmux has-session -t "=$SESSION" 2>/dev/null
}

validate_options() {
    [[ "$SESSION" =~ ^[a-zA-Z0-9_-]+$ ]] || die "Invalid tmux session name: $SESSION"
    [[ "$PROFILE" = legacy || "$PROFILE" = jetson ]] || die "Invalid profile: $PROFILE"
    [[ "$DETECT_SHOW_IMAGE" = true || "$DETECT_SHOW_IMAGE" = false ]] || die "Invalid --detect-show-image value: $DETECT_SHOW_IMAGE"
    [[ "$AGENT_PORT" =~ ^[1-9][0-9]{0,4}$ && "$AGENT_PORT" -le 65535 ]] || die "Invalid AGENT_PORT: $AGENT_PORT"
    [[ "$ROS_DOMAIN_ID" =~ ^(0|[1-9][0-9]{0,2})$ && "$ROS_DOMAIN_ID" -le 232 ]] || die "Invalid ROS_DOMAIN_ID: $ROS_DOMAIN_ID"
    [[ "$SITL_INSTANCE" =~ ^(0|[1-9][0-9]{0,2})$ && "$SITL_INSTANCE" -le 249 ]] || die "Invalid SITL_INSTANCE: $SITL_INSTANCE"
    [[ "$SIM_READY_TIMEOUT" =~ ^[1-9][0-9]{0,3}$ ]] || die "Invalid SIM_READY_TIMEOUT: $SIM_READY_TIMEOUT"
    local delay
    for delay in "$AGENT_DELAY" "$BRIDGE_DELAY" "$DETECT_DELAY" "$CONTROL_DELAY"; do
        [[ "$delay" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "Launch delays must be nonnegative numbers: $delay"
    done
}

validate_paths() {
    require_cmd make
    require_cmd gz
    [[ -d "$WS_DIR" ]] || die "WS_DIR does not exist: $WS_DIR"
    WS_DIR="$(cd -- "$WS_DIR" && pwd -P)"
    PX4_DIR="${PX4_DIR:-$(dirname -- "$WS_DIR")/PX4-1.17.0-2026_Season}"
    [[ -d "$PX4_DIR" ]] || die "PX4_DIR does not exist: $PX4_DIR"
    PX4_DIR="$(cd -- "$PX4_DIR" && pwd -P)"
    AGENT_BIN="${XRCE_AGENT_BIN:-$WS_DIR/build/sim-deps/xrce-agent-v2.4.2/bin/MicroXRCEAgent}"
    [[ -x "$AGENT_BIN" && ! -d "$AGENT_BIN" ]] || die "Micro XRCE-DDS Agent v2.4.2 not found at $AGENT_BIN. Run scripts/build_sim_agent.sh or set XRCE_AGENT_BIN."
    AGENT_BIN="$(realpath -- "$AGENT_BIN")"
    [[ -x "$ROS_PYTHON" ]] || die "ROS Python interpreter not available: $ROS_PYTHON"
    [[ -r "$ROS_SETUP" ]] || die "ROS setup file does not exist: $ROS_SETUP"
    ROS_SETUP="$(realpath -- "$ROS_SETUP")"
    WS_INSTALL_SETUP="${WS_INSTALL_SETUP:-$WS_DIR/install/local_setup.bash}"
    [[ -r "$WS_INSTALL_SETUP" ]] || die "Workspace overlay missing: $WS_INSTALL_SETUP. Build $WS_DIR first."
    WS_INSTALL_SETUP="$(realpath -- "$WS_INSTALL_SETUP")"
    [[ -x "$WS_DIR/bridge.sh" ]] || die "bridge.sh is missing or not executable: $WS_DIR/bridge.sh"
    [[ -r "$WS_DIR/scripts/check_sim_transport.py" ]] || die "SITL transport check is missing below $WS_DIR/scripts."
    validate_agent
    "$WS_DIR/bridge.sh" --check
}

check_launch_inputs() {
    "$ROS_PYTHON" - "$WS_DIR" "$AGENT_PORT" "$DETECT_ARGS" "$CONTROL_ARGS" "${1:-}" "${2:-}" <<'PY'
from pathlib import Path
import os
import shlex
import socket
import sys

workspace, port, detect_args, control_args, detect_model, control_model = sys.argv[1:]
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
    try:
        probe.bind(('0.0.0.0', int(port)))
    except OSError as exc:
        sys.exit(f'ERROR: Agent UDP port {port} is unavailable: {exc}')
if not detect_model:
    sys.exit(0)

for arg in shlex.split(detect_args):
    if arg.startswith('weights_path:='):
        detect_model = arg.split(':=', 1)[1]
control_tokens = iter(shlex.split(control_args))
for arg in control_tokens:
    if arg == '--model-path':
        control_model = next(control_tokens, '')
    elif arg.startswith('--model-path='):
        control_model = arg.split('=', 1)[1]
for component, value in [('detect', detect_model), ('control', control_model)]:
    model = Path(workspace) / Path(value).expanduser()
    if not value or not model.is_file() or not os.access(model, os.R_OK):
        sys.exit(f'ERROR: {component} model file is not readable: {model}')
PY
}

select_px4_target() {
    local target extra airframe model
    read -r SITL_CONFIG target extra <<< "$PX4_TARGET"
    [[ "$SITL_CONFIG" =~ ^px4_sitl(_[a-zA-Z0-9]+)?$ && "$target" = gz_* && -z "$extra" ]] || \
        die "PX4_TARGET must be a SITL configuration and Gazebo target (for example, 'px4_sitl gz_x500_depth')."
    SIM_MODEL=''
    SIM_WORLD="${PX4_GZ_WORLD:-}"
    for airframe in "$PX4_DIR"/ROMFS/px4fmu_common/init.d-posix/airframes/*_gz_*; do
        [[ -f "$airframe" ]] || continue
        model="${airframe##*/}"
        model="${model#*_}"
        if [[ "$target" = "$model" ]]; then
            SIM_MODEL="$model"
            break
        fi
        if [[ "$target" = "${model}_"* && "${#model}" -gt "${#SIM_MODEL}" ]]; then
            SIM_MODEL="$model"
        fi
    done
    [[ -n "$SIM_MODEL" ]] || die "Gazebo airframe not found for $target in $PX4_DIR."
    if [[ "$target" != "$SIM_MODEL" ]]; then
        SIM_WORLD="${target#"${SIM_MODEL}_"}"
    fi
    if [[ -n "$SIM_WORLD" && ! -f "$PX4_DIR/Tools/simulation/gz/worlds/$SIM_WORLD.sdf" ]]; then
        die "Gazebo world not found: $SIM_WORLD"
    fi
    local build_config="$SITL_CONFIG"
    if [[ "$SITL_CONFIG" = px4_sitl ]]; then
        build_config=px4_sitl_default
    fi
    PX4_BUILD_DIR="$PX4_DIR/build/$build_config"
}

shell_args() {
    "$ROS_PYTHON" -c 'import shlex, sys; print(shlex.join(shlex.split(sys.argv[1])))' "$1"
}

start_component() {
    local name="$1"
    local command="$2"
    local target="$SESSION:$name"
    if [[ "$name" != agent ]]; then
        tmux new-window -d -t "$SESSION:" -n "$name" -c "$WS_DIR" 'sleep infinity'
    fi
    tmux set-option -w -t "$target" remain-on-exit on
    tmux respawn-pane -k -t "$target" "exec /bin/bash --noprofile --norc -c $(quote "set -e; exec > >(tee -a -- $(quote "$RUN_DIR/$name.log")) 2>&1; $RUN_ENV; $command")"
}

pane_is_live() {
    local dead
    dead="$(tmux display-message -p -t "$SESSION:$1" '#{pane_dead}' 2>/dev/null)" || return 1
    [[ "$dead" = 0 ]]
}

kill_session() {
    local session_id="$1"
    local run_dir="$2"
    local panes
    panes="$(tmux list-panes -s -t "$session_id" -F '#{pane_pid}' 2>/dev/null)" || return 0
    if [[ -n "$run_dir" && -n "$panes" ]]; then
        local -a pane_pids
        mapfile -t pane_pids <<< "$panes"
        /usr/bin/python3 "$SCRIPT_DIR/stop_sim_processes.py" "${run_dir##*/}" "${pane_pids[@]}" || \
            printf 'Could not confirm cleanup of all SITL pane processes.\n' >&2
    fi
    tmux kill-session -t "$session_id" 2>/dev/null || true
}

stop_stack() {
    if session_exists; then
        local session_id run_dir
        session_id="$(tmux display-message -p -t "=$SESSION:" '#{session_id}')"
        run_dir="$(tmux show-option -qv -t "$session_id" @sim_run_dir)"
        kill_session "$session_id" "$run_dir"
        echo "Stopped tmux session: $SESSION"
    else
        echo "No tmux session found: $SESSION"
    fi
}

status_stack() {
    if session_exists; then
        tmux list-panes -s -t "=$SESSION" -F '#{window_name}: #{?pane_dead,exited (#{pane_dead_status}),running}'
        tmux show-option -qv -t "$SESSION" @sim_run_dir
    else
        echo "No tmux session found: $SESSION"
    fi
}

attach_stack() {
    session_exists || die "No tmux session found: $SESSION"
    tmux attach-session -t "=$SESSION"
}

cleanup_failed_start() {
    local status="$1"
    if [[ "$status" -eq 0 ]]; then
        return
    fi
    if [[ -n "${STARTUP_PROBE_PID:-}" ]]; then
        kill "$STARTUP_PROBE_PID" 2>/dev/null || true
        wait "$STARTUP_PROBE_PID" 2>/dev/null || true
    fi
    kill_session "$STARTUP_SESSION_ID" "$RUN_DIR"
    printf 'Stopped the incomplete SITL session. Logs retained at %s\n' "$RUN_DIR" >&2
}

wait_for_check() {
    local stage="$1"
    shift
    local -a components=(agent px4 bridge)
    if [[ "$stage" = detect || "$stage" = control ]]; then
        components+=(detect)
    fi
    if [[ "$stage" = control ]]; then
        components+=(control)
    fi
    local probe_pid component
    (
        set +u
        # shellcheck disable=SC1090
        source "$ROS_SETUP"
        # shellcheck disable=SC1090
        source "$WS_INSTALL_SETUP"
        exec "$ROS_PYTHON" "$WS_DIR/scripts/check_sim_transport.py" "$PROFILE" "$SIM_READY_TIMEOUT" "$@"
    ) > >(tee -a -- "$RUN_DIR/$stage-readiness.log") 2>&1 &
    probe_pid=$!
    STARTUP_PROBE_PID="$probe_pid"
    while kill -0 "$probe_pid" 2>/dev/null; do
        for component in "${components[@]}"; do
            if ! pane_is_live "$component"; then
                kill "$probe_pid" 2>/dev/null || true
                wait "$probe_pid" 2>/dev/null || true
                STARTUP_PROBE_PID=''
                die "$component exited during startup. See $RUN_DIR/$component.log"
            fi
        done
        sleep 0.25
    done
    if ! wait "$probe_pid"; then
        STARTUP_PROBE_PID=''
        die "$stage did not become ready. See $RUN_DIR/$stage-readiness.log and component logs."
    fi
    STARTUP_PROBE_PID=''
}

start_stack() {
    validate_options
    validate_paths
    select_px4_target
    local detect_args control_args
    detect_args="$(shell_args "$DETECT_ARGS")" || die "Invalid detect arguments."
    control_args="$(shell_args "$CONTROL_ARGS")" || die "Invalid control arguments."
    local control_entry=test
    if [[ "$PROFILE" = jetson ]]; then
        control_entry=test_jetson
    fi
    local detect_model='' control_model=''
    if [[ "$TRANSPORT_ONLY" = false ]]; then
        local install_prefix control_prefix detect_prefix
        install_prefix="$(dirname -- "$WS_INSTALL_SETUP")"
        control_prefix="$install_prefix/control"
        detect_prefix="$install_prefix/detect"
        if [[ "$(cat -- "$install_prefix/.colcon_install_layout" 2>/dev/null || true)" = merged ]]; then
            control_prefix="$install_prefix"
            detect_prefix="$install_prefix"
        fi
        [[ -x "$control_prefix/lib/control/$control_entry" ]] || die "Control entry point '$control_entry' missing from the workspace. Rebuild control first."
        [[ -x "$detect_prefix/lib/detect/test" ]] || die "Detection entry point missing from the workspace. Rebuild detect first."
        detect_model="$detect_prefix/share/detect/models/26n_0807_bright_needle.pt"
        control_model="$control_prefix/share/control/models/26n_0807_bright_needle.pt"
    fi

    if session_exists; then
        [[ "$RESTART_EXISTING" = true ]] || die "tmux session '$SESSION' already exists. Use restart, stop, attach, or status."
        stop_stack
    fi
    check_launch_inputs "$detect_model" "$control_model"

    printf 'Building %s and its Gazebo plugins.\n' "$SITL_CONFIG"
    make -C "$PX4_DIR" "$SITL_CONFIG" px4 px4_gz_plugins "PYTHON_EXECUTABLE=$ROS_PYTHON"
    [[ -x "$PX4_BUILD_DIR/bin/px4" && -r "$PX4_BUILD_DIR/etc/init.d-posix/rcS" && -r "$PX4_BUILD_DIR/rootfs/gz_env.sh" ]] || \
        die "SITL executable or generated Gazebo setup is missing under $PX4_BUILD_DIR."

    mkdir -p -- "$WS_DIR/log/sim"
    RUN_DIR="$(mktemp -d -- "$WS_DIR/log/sim/$SESSION.XXXXXXXX")"
    mkdir -- "$RUN_DIR/rootfs" "$RUN_DIR/ros"
    ln -s -- "$PX4_BUILD_DIR/rootfs/gz_env.sh" "$RUN_DIR/rootfs/gz_env.sh"
    GZ_PARTITION="${RUN_DIR##*/}"
    export ROS_DOMAIN_ID ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export GZ_PARTITION GZ_IP=127.0.0.1 ROS_LOG_DIR="$RUN_DIR/ros"
    RUN_ENV="unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONHOME PYTHONPATH LD_LIBRARY_PATH;"
    RUN_ENV+=" export PATH=$(quote "$PATH") ROS_DOMAIN_ID=$(quote "$ROS_DOMAIN_ID") ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
    RUN_ENV+=" GZ_PARTITION=$(quote "$GZ_PARTITION") GZ_IP=127.0.0.1 ROS_LOG_DIR=$(quote "$ROS_LOG_DIR") PYTHONUNBUFFERED=1"
    if [[ -n "${ROS_GZ_HARMONIC_PREFIX:-}" ]]; then
        RUN_ENV+=" ROS_GZ_HARMONIC_PREFIX=$(quote "$ROS_GZ_HARMONIC_PREFIX")"
    fi
    local source_ros source_ws
    source_ros="source $(quote "$ROS_SETUP")"
    source_ws="source $(quote "$WS_INSTALL_SETUP")"
    local sync_timestamps=1 px4_headless='' detect_profile='' control_profile=''
    if [[ "$PROFILE" = jetson ]]; then
        sync_timestamps=0
        detect_profile='-p jetson_profile:=true -p use_sim_time:=true'
        control_profile='--ros-args -p use_sim_time:=true'
    fi
    if [[ "$GAZEBO_HEADLESS" = true ]]; then
        px4_headless='HEADLESS=1 '
    fi
    local control_headless_arg=''
    if [[ "$CONTROL_HEADLESS" = true ]]; then
        control_headless_arg='--headless'
    fi

    STARTUP_SESSION_ID="$(tmux new-session -d -P -F '#{session_id}' -s "$SESSION" -n agent -c "$WS_DIR" 'sleep infinity')"
    trap 'cleanup_failed_start "$?"' EXIT
    tmux set-option -t "$SESSION" @sim_run_dir "$RUN_DIR"
    printf 'Starting %s profile in tmux %s\nROS_DOMAIN_ID=%s GZ_PARTITION=%s UDP port=%s\nLogs: %s\n' \
        "$PROFILE" "$SESSION" "$ROS_DOMAIN_ID" "$GZ_PARTITION" "$AGENT_PORT" "$RUN_DIR"
    start_component agent "sleep $AGENT_DELAY; $source_ros; exec $(quote "$AGENT_BIN") udp4 -p $AGENT_PORT"
    start_component px4 "unset PX4_GZ_STANDALONE PX4_GZ_MODEL_NAME; exec env ${px4_headless}PX4_SIM_MODEL=$(quote "$SIM_MODEL") PX4_GZ_WORLD=$(quote "$SIM_WORLD") PX4_UXRCE_DDS_NS= PX4_UXRCE_DDS_PORT=$AGENT_PORT PX4_PARAM_UXRCE_DDS_PTCFG=1 PX4_PARAM_UXRCE_DDS_SYNCT=$sync_timestamps $(quote "$PX4_BUILD_DIR/bin/px4") -i $SITL_INSTANCE -w $(quote "$RUN_DIR/rootfs") $(quote "$PX4_BUILD_DIR/etc")"
    start_component bridge "sleep $BRIDGE_DELAY; $source_ros; exec $(quote "$WS_DIR/bridge.sh")"
    wait_for_check transport

    if [[ "$TRANSPORT_ONLY" = true ]]; then
        echo 'SITL transport ready.'
    else
        start_component detect "sleep $DETECT_DELAY; $source_ros; $source_ws; exec ros2 run detect test --ros-args -p show_image:=$DETECT_SHOW_IMAGE $detect_args $detect_profile"
        wait_for_check detect --node "$DETECT_NODE_NAME"
        start_component control "sleep $CONTROL_DELAY; $source_ros; $source_ws; exec ros2 run control $control_entry $control_headless_arg $control_args $control_profile"
        wait_for_check control --node "$CONTROL_NODE_NAME"
        echo 'SITL, detection and control are ready.'
    fi
    tmux select-window -t "$SESSION:px4"
    trap - EXIT
    printf 'Inspect with %s status --session %s\n' "$0" "$SESSION"

    if [[ "$ATTACH_AFTER_START" = true ]]; then
        attach_stack
    fi
}

action=start
if [[ $# -gt 0 && "$1" != -* ]]; then
    action="$1"
    shift
fi
while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile) PROFILE="${2:?missing value for --profile}"; shift ;;
        --transport-only) TRANSPORT_ONLY=true ;;
        --no-attach) ATTACH_AFTER_START=false ;;
        --restart-existing) RESTART_EXISTING=true ;;
        --session) SESSION="${2:?missing value for --session}"; shift ;;
        --px4-dir) PX4_DIR="${2:?missing value for --px4-dir}"; shift ;;
        --ws-dir) WS_DIR="${2:?missing value for --ws-dir}"; shift ;;
        --gazebo-headless) GAZEBO_HEADLESS=true ;;
        --detect-show-image) DETECT_SHOW_IMAGE="${2:?missing value for --detect-show-image}"; shift ;;
        --control-headless) CONTROL_HEADLESS=true ;;
        --detect-args) DETECT_ARGS="${2:?missing value for --detect-args}"; shift ;;
        --control-args) CONTROL_ARGS="${2:?missing value for --control-args}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1" ;;
    esac
    shift
done

case "$action" in
    help) usage; exit 0 ;;
    start|restart|stop|attach|status) require_cmd tmux ;;
    *) die "Unknown action: $action" ;;
esac

case "$action" in
    start) start_stack ;;
    restart) RESTART_EXISTING=true; start_stack ;;
    stop) stop_stack ;;
    attach) attach_stack ;;
    status) status_stack ;;
esac
