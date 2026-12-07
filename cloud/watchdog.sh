#!/usr/bin/env bash
# Keeps the experiment queue alive without an interactive session (started by cloud/ensure_queue.sh; tmux session
# "egomatch_watchdog").  Every 20 seconds it
#   * restarts lane workers that died and the tmux keeper (cloud/ensure_queue.sh),
#   * requeues a job listed in <workspace>/queue/keepalive.txt ("<job name> <max retries>", one per line) that exited
#     with an error: its status file is renamed, the worker picks the job up again and the job resumes where it can
#     (training: newest checkpoint).  A job that failed in less than five minutes makes the watchdog wait 90 s first,
#     so a job that breaks at once is not spun; after <max retries> failures it is left alone.
#   * traces the memory of the container to logs/memory.log.  The container is limited (125 GiB on 2026-12-04, far
#     below the 1 TB of the machine) and ONE out-of-memory event kills everything in it (memory.oom.group = 1), which
#     is what restarted the container twice on 2026-12-04.  Three samples in a row with more than 92 % of the limit in
#     process + shared memory (page cache excluded): the light lanes ("gpu2", "gpu3") are stopped and paused for ten
#     minutes to save the training of the GPU lane (logs/watchdog.log).
#   * guards the GPU memory the same way: a training of the GPU lane dies of a CUDA out-of-memory error (2026-12-04)
#     when the light lanes take the rest of its memory, so the extra lane "gpu3" is stopped and paused for ten minutes
#     when the GPU holds more than queue/GPU_LIMIT_MIB MiB (default 74000) for three samples in a row.
#   * notes a nearly full data disk in logs/DISK_LOW.
# Everything it does is logged to <workspace>/logs/watchdog.log;  touch queue/STOP_WATCHDOG to pause it.
set -uo pipefail
WORKSPACE="${1:?workspace}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
Q="${WORKSPACE}/queue"
LOG="${WORKSPACE}/logs/watchdog.log"
MEM_LOG="${WORKSPACE}/logs/memory.log"
note() { echo "$(date '+%F %T') $*" >> "${LOG}"; }
mib() { cat "$1" 2>/dev/null || echo 0; }
note "watchdog started (pid $$)"
high=0
last_brake=0
gpu_high=0
last_gpu_brake=0
while true; do
    if [[ ! -f "${Q}/STOP_WATCHDOG" ]]; then
        bash "${CODE}/cloud/ensure_queue.sh" "${WORKSPACE}" > /dev/null 2>&1
        if [[ -f "${Q}/keepalive.txt" ]]; then
            while read -r name limit _; do
                [[ -z "${name}" || "${name:0:1}" == "#" ]] && continue
                limit="${limit:-5}"
                status="${Q}/logs/${name}.status"
                [[ -f "${status}" && ! -f "${status}.givenup" ]] || continue
                rc="$(awk '{print $1}' "${status}" | cut -d= -f2)"
                [[ "${rc:-0}" != "0" ]] || continue
                count_file="${Q}/logs/${name}.retries"
                n="$(cat "${count_file}" 2>/dev/null || echo 0)"
                n="${n:-0}"
                if [[ "${n}" -ge "${limit}" ]]; then
                    > "${status}.givenup"
                    note "${name}: failed ${n} time(s), giving up"
                    continue
                fi
                secs="$(awk '{print $NF}' "${status}" | cut -d= -f2)"            # seconds=<n> is the last field
                [[ "${secs:-0}" -lt 300 ]] && sleep 90
                echo $(( n + 1 )) > "${count_file}"
                mv "${status}" "${status}.fail$(( n + 1 ))"
                note "${name}: exit ${rc} after ${secs:-?} s -> requeued (retry $(( n + 1 )) of ${limit})"
            done < "${Q}/keepalive.txt"
        fi
    fi
    free_gb="$(df -BG --output=avail "${WORKSPACE}" 2>/dev/null | tail -n 1 | tr -dc '0-9')"
    if [[ -n "${free_gb}" && "${free_gb}" -lt 30 ]]; then
        [[ -f "${WORKSPACE}/logs/DISK_LOW" ]] || { > "${WORKSPACE}/logs/DISK_LOW"; note "LESS THAN ${free_gb} GB LEFT ON ${WORKSPACE}"; }
    fi
    # The brake counts what cannot be reclaimed (process memory + shared memory); the page cache also fills the cgroup
    # up to its limit while datasets are read and is harmless.
    find "${Q}" -maxdepth 2 -name MEMORY_BRAKE -mmin +9 -delete 2>/dev/null          # the paused lane may come back
    if [[ -r /sys/fs/cgroup/memory.current ]]; then
        cur=$(( $(mib /sys/fs/cgroup/memory.current) / 1048576 ))
        max=$(( $(mib /sys/fs/cgroup/memory.max) / 1048576 ))
        [[ "${max}" -lt 0 ]] && max=0
        anon=$(awk '/^anon / {print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null)
        shmem=$(awk '/^shmem / {print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null)
        core=$(( (${anon:-0} + ${shmem:-0}) / 1048576 ))
        echo "$(date '+%F %T') ${cur} MiB of ${max} MiB (anon+shmem ${core} MiB) | $(grep -E '^(anon|file|shmem) ' /sys/fs/cgroup/memory.stat 2>/dev/null | tr '\n' ' ')| oom_kill $(awk '/^oom_kill / {print $2}' /sys/fs/cgroup/memory.events 2>/dev/null)" >> "${MEM_LOG}"
        if [[ "${max}" -gt 0 && $(( core * 100 )) -gt $(( max * 92 )) ]]; then
            high=$(( high + 1 ))
            if [[ ${high} -ge 3 && $(( $(date +%s) - last_brake )) -gt 600 ]]; then
                last_brake="$(date +%s)"
                high=0
                note "MEMORY anon+shmem ${core} MiB of ${max} MiB: stopping the light lanes (tmux egomatch_queue_gpu2 / gpu3) to save the container"
                > "${Q}/gpu2/MEMORY_BRAKE"
                > "${Q}/gpu3/MEMORY_BRAKE"
                tmux kill-session -t "=egomatch_queue_gpu2" 2>/dev/null
                tmux kill-session -t "=egomatch_queue_gpu3" 2>/dev/null
            fi
        else
            high=0
        fi
    fi
    # The GPU brake needs no training to run in the GPU lane: raise queue/GPU_LIMIT_MIB when a phase uses the card alone.
    find "${Q}/gpu3" -maxdepth 1 -name GPU_BRAKE -mmin +9 -delete 2>/dev/null
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')"
    limit="$(tr -dc '0-9' < "${Q}/GPU_LIMIT_MIB" 2>/dev/null)"
    limit="${limit:-74000}"
    if [[ -n "${used}" && "${used}" -gt "${limit}" ]]; then
        gpu_high=$(( gpu_high + 1 ))
        if [[ ${gpu_high} -ge 3 && $(( $(date +%s) - last_gpu_brake )) -gt 600 ]]; then
            last_gpu_brake="$(date +%s)"
            gpu_high=0
            note "GPU memory ${used} MiB of ${limit}: stopping the extra lane (tmux egomatch_queue_gpu3)"
            > "${Q}/gpu3/GPU_BRAKE"
            tmux kill-session -t "=egomatch_queue_gpu3" 2>/dev/null
        fi
    else
        gpu_high=0
    fi
    sleep 20
done
