#!/usr/bin/env bash
# A small job queue for the cloud host: nothing has to wait for an interactive session.
#
#   Jobs are shell snippets in   <workspace>/queue/<lane>/NNN_name.job   (lane = queue that one worker drains in
#   alphabetical order, one job at a time).  A worker is a detached tmux session "egomatch_queue_<lane>" started with
#     bash cloud/queue.sh <workspace> start [lane]        (default lanes: gpu aux)
#   Each job runs with the workspace venv active and
#     EGOMATCH_WORKSPACE  <workspace>            EGOMATCH_DIR       the code directory (this script's ../..)
#     EGOMATCH_DATA       <workspace>/datasets   EGOMATCH_WEIGHTS   <workspace>/weights
#     EGOMATCH_RUNS       <workspace>/runs       EGOMATCH_RESULTS   <workspace>/results   (JSON / tables / figures)
#     EGOMATCH_REPOS      <workspace>/repos
#   Its output goes to queue/logs/<NNN_name>.log, its exit status to queue/logs/<NNN_name>.status.
#
#   bash cloud/queue.sh <workspace> add <lane> <NNN_name> '<command>'     enqueue (quotes: one shell word)
#   bash cloud/queue.sh <workspace> list                                     jobs, status, worker
#   bash cloud/queue.sh <workspace> log <NNN_name> [lines]                  tail of a job log
#   bash cloud/queue.sh <workspace> stop <lane>                              worker exits after the current job
#   bash cloud/queue.sh <workspace> kill <lane>                              kill the current job and its worker
# The GPU lane holds the long jobs (training); "aux" is for downloads and conversions; more lanes can be added for
# light GPU jobs that may run next to a big one (e.g. "gpu2").
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${1:?workspace}"
Q="${WORKSPACE}/queue"
shift

worker() {
    local lane="$1" job name log start rc
    source "${SCRIPT_DIR}/common.sh"
    egomatch_activate "${WORKSPACE}"
    export EGOMATCH_WORKSPACE="${WORKSPACE}" EGOMATCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
    export EGOMATCH_DATA="${WORKSPACE}/datasets" EGOMATCH_WEIGHTS="${WORKSPACE}/weights" EGOMATCH_REPOS="${WORKSPACE}/repos"
    export EGOMATCH_RUNS="${WORKSPACE}/runs" EGOMATCH_RESULTS="${WORKSPACE}/results"
    export EGOMATCH_WEIGHTS_DIR="${WORKSPACE}/weights/dinov2_vitb14"
    export PIP_CACHE_DIR="${WORKSPACE}/.pip_cache" MPLBACKEND=Agg PYTHONUNBUFFERED=1 OPENCV_IO_ENABLE_OPENEXR=1
    mkdir -p "${Q}/${lane}" "${Q}/logs" "${EGOMATCH_RUNS}" "${EGOMATCH_RESULTS}"
    cd "${EGOMATCH_DIR}"
    # The jobs of the light lanes get a lower CPU priority than the training of the GPU lane, whose eight loader
    # workers need their cores: without it a pair export (32 loader processes) next to a bench dropped S1 from 39.5 to
    # 30 pairs/s on 2026-12-05 (16 cores in the container).  A lower priority is not enough -- the container's CPU quota
    # throttles every process of it alike once the quota is used up (cpu.pressure "full" 33 %) -- so the jobs of these
    # lanes also get few CPU threads: two for PyTorch / OpenMP (a job that computes on the CPU, OmniGlue, sets its own)
    # and four processes to load pairs instead of 32.
    nice="0"
    [[ "${lane}" == "gpu" ]] || nice="10"
    if [[ "${nice}" != "0" ]]; then
        export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 EGOMATCH_CPU_THREADS=2 EGOMATCH_LOAD_WORKERS=4
    fi
    echo "worker of lane '${lane}' started $(date '+%F %T') in ${Q}/${lane} (nice ${nice})"
    while true; do
        if [[ -f "${Q}/${lane}/STOP" ]]; then
            echo "STOP found: worker of lane '${lane}' exits $(date '+%F %T')"
            rm -f "${Q}/${lane}/STOP"
            exit 0
        fi
        job=""
        for candidate in $(ls -1 "${Q}/${lane}"/*.job 2>/dev/null | sort); do
            name="$(basename "${candidate}" .job)"
            if [[ ! -f "${Q}/logs/${name}.status" ]]; then
                job="${candidate}"
                break
            fi
        done
        if [[ -z "${job}" ]]; then
            sleep 20
            continue
        fi
        name="$(basename "${job}" .job)"
        log="${Q}/logs/${name}.log"
        start="$(date +%s)"
        echo "=== [${lane}] ${name} started $(date '+%F %T') (pid $$)"
        set +e
        nice -n "${nice}" bash "${job}" > "${log}" 2>&1 < /dev/null
        rc=$?
        set -e
        echo "exit=${rc} start=$(date -d "@${start}" '+%F %T') end=$(date '+%F %T') seconds=$(( $(date +%s) - start ))" \
            > "${Q}/logs/${name}.status"
        echo "=== [${lane}] ${name} finished with exit ${rc} after $(( $(date +%s) - start )) s"
    done
}

case "${1:-}" in
    start)
        shift
        lanes=("$@")
        [[ ${#lanes[@]} -eq 0 ]] && lanes=(gpu aux)
        for lane in "${lanes[@]}"; do
            mkdir -p "${Q}/${lane}" "${Q}/logs"
            if tmux has-session -t "=egomatch_queue_${lane}" 2>/dev/null; then
                echo "worker of lane '${lane}' already runs (tmux: egomatch_queue_${lane})"
            else
                tmux new-session -d -s "egomatch_queue_${lane}" "bash '${SCRIPT_DIR}/queue.sh' '${WORKSPACE}' _worker '${lane}' >> '${Q}/logs/_worker_${lane}.log' 2>&1"
                echo "worker of lane '${lane}' started (tmux: egomatch_queue_${lane})"
            fi
        done
        ;;
    _worker)
        worker "$2"
        ;;
    add)
        lane="${2:?lane}" name="${3:?job name (use NNN_name)}"
        command="${4:?command}"
        [[ "${name}" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "job name must be [A-Za-z0-9_.-]+" >&2; exit 1; }
        mkdir -p "${Q}/${lane}"
        printf '%s\n' "#!/usr/bin/env bash" "# job ${name} (lane ${lane}), enqueued $(date '+%F %T')" "set -uo pipefail" \
            "cd \"\${EGOMATCH_DIR}\"" "${command}" > "${Q}/${lane}/${name}.job"
        echo "queued ${Q}/${lane}/${name}.job"
        ;;
    list)
        printf '%-6s %-40s %-9s %s\n' LANE JOB STATE INFO
        for lane_dir in "${Q}"/*/; do
            lane="$(basename "${lane_dir}")"
            for job in $(ls -1 "${lane_dir}"*.job 2>/dev/null | sort); do
                name="$(basename "${job}" .job)"
                if [[ -f "${Q}/logs/${name}.status" ]]; then
                    state="done($(awk '{print $1}' "${Q}/logs/${name}.status" | cut -d= -f2))"
                    info="$(awk '{print $NF, $4}' "${Q}/logs/${name}.status" | sed 's/start=//')"
                elif tmux has-session -t "=egomatch_queue_${lane}" 2>/dev/null && grep "\] ${name} \(started\|finished\)" "${Q}/logs/_worker_${lane}.log" 2>/dev/null | tail -n 1 | grep -q "started"; then
                    state="running"                                                  # the latest event of the job is its start
                    info="since $(grep "\] ${name} started" "${Q}/logs/_worker_${lane}.log" | tail -n 1 | sed -E 's/.*started ([0-9-]+ [0-9:]+).*/\1/')"
                else
                    state="pending"
                    info=""
                fi
                printf '%-6s %-40s %-9s %s\n' "${lane}" "${name}" "${state}" "${info}"
            done
        done
        echo "workers: $(tmux ls 2>/dev/null | grep -o 'egomatch_queue_[a-z0-9]*' | tr '\n' ' ')"
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
        df -h "${WORKSPACE}" 2>/dev/null | tail -n 1 | awk '{print "disk " $4 " free of " $2 " (" $5 " used)"}'
        ;;
    log)
        tail -n "${3:-40}" "${Q}/logs/${2}.log"
        ;;
    stop)
        touch "${Q}/${2:?lane}/STOP"
        echo "the worker of lane '${2}' exits after its current job"
        ;;
    kill)
        lane="${2:?lane}"
        tmux kill-session -t "=egomatch_queue_${lane}" 2>/dev/null || true
        rm -f "${Q}/${lane}/STOP"
        echo "worker of lane '${lane}' killed (a running job may continue: check nvidia-smi / ps)"
        ;;
    *)
        sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
