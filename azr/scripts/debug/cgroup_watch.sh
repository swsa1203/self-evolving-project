#!/usr/bin/env bash
# 학습 잡의 cgroup 메모리를 60초마다 찍는다.
#
# 왜 있는가 (2026-08-11): arm2 런이 8~13시간마다 트레이너 actor 만 조용히 죽는다.
# 파이썬 예외도, CUDA OOM 도, dmesg 의 OOM 킬 기록도 없다. sacct MaxRSS 는 30초
# 샘플이라 죽기 직전의 급등을 놓칠 수 있어서, cgroup 을 직접 촘촘히 본다.
# usage 는 page cache 를 포함한다 -- 매 스텝 렌더한 프레임을 NFS 에 쓰므로
# 그쪽이 부풀어 한계에 닿는지가 확인 대상이다.
#
#   bash azr/scripts/debug/cgroup_watch.sh <jobid> [간격초]
set -uo pipefail
JOB="${1:?jobid 가 필요하다}"; INT="${2:-60}"
C="/sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${JOB}"
OUT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/logs/cgroup_${JOB}.tsv"
[ -d "$C" ] || { echo "cgroup 이 없다: $C" >&2; exit 1; }
printf 'time\tusage_GiB\tmax_GiB\tcache_GiB\trss_GiB\tfailcnt\toom_kill\n' > "$OUT"
while [ -d "$C" ]; do
    u=$(cat "$C/memory.usage_in_bytes" 2>/dev/null) || break
    m=$(cat "$C/memory.max_usage_in_bytes" 2>/dev/null)
    f=$(cat "$C/memory.failcnt" 2>/dev/null)
    k=$(awk '/^oom_kill /{print $2}' "$C/memory.oom_control" 2>/dev/null)
    # total_* 를 읽는다. 이 cgroup 자체는 프로세스를 직접 담지 않고 하위
    # step_batch/step_extern 에 들어 있어서 cache/rss 는 0으로 나온다.
    ca=$(awk '/^total_cache /{print $2}' "$C/memory.stat" 2>/dev/null)
    rs=$(awk '/^total_rss /{print $2; exit}' "$C/memory.stat" 2>/dev/null)
    awk -v t="$(date '+%m-%d %H:%M:%S')" -v u="$u" -v m="$m" -v ca="$ca" -v rs="$rs" \
        -v f="$f" -v k="$k" 'BEGIN{g=1073741824;
        printf "%s\t%.1f\t%.1f\t%.1f\t%.1f\t%s\t%s\n", t,u/g,m/g,ca/g,rs/g,f,k}' >> "$OUT"
    sleep "$INT"
done
echo "[$(date '+%m-%d %H:%M:%S')] cgroup 사라짐 (잡 종료)" >> "$OUT"
