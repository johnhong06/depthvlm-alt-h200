#!/usr/bin/env bash
# H200 진입점 (gpu-request 이슈의 실행 명령 한 줄) — DepthVLM-4B 에 기하 정보를 더하는 '자리' 비교: 인코더 직접 학습 (enc) · 마스크 없는 토큰 (open) · 읽기 전용 토큰 (tok = 우리). GPU 1 장.
#   세 줄은 사진 373,899 장 · 순서 · 손실 · 헤드 · LoRA 크기 (25.17 M) · 걸음 수 (93,474) · 시작 값이 모두 같고, LoRA 가 붙는 자리와 '패치가 토큰을 보는가' 만 다르다. 평가 6 세트와 질문 답 (VQA) 평가는 로컬에서 한다.
#   bash run.sh check  [DATA_REPO=… DATA_TOKEN=…]     1–2 분: 파이썬 · GPU · CPU · RAM · 여유 공간 · 외부 접속 · 받을 조각이 다 있는지. 설치 안 함
#   bash run.sh smoke  DATA_REPO=… DATA_TOKEN=…       약 1 시간: 코드 점검 (끄면 원래와 비트까지 같은가 · 기울기가 어디까지 닿는가) → 세 줄의 첫 200 걸음 (우리 줄은 로컬 기록과 대조) → 이어 하기
#                                                     → 가장 큰 사진의 메모리 → 셋을 같이 돌릴 때의 속도 → 표 (사진 한 장의 시간 · 본 실행 어림)
#   bash run.sh lr     [ARMS=enc,open] [PAR=1] DATA_REPO=… DATA_TOKEN=…      대안의 LoRA 학습률 고르기: 3e-5 · 1e-4 · 3e-4 를 앞 20,000 장으로 → 검증 700 장의 SILog (가장자리가 뽑히면 바깥 한 칸을 더)
#   bash run.sh run ARMS=enc|open|tok[,…] [LR_ENC=…] [LR_OPEN=…] [PAR=1] [SEED=0] DATA_REPO=… DATA_TOKEN=…   본 실행: 전체 학습 + 검증 700 장. 쉼표로 여럿을 주면 PAR 개까지 같이
# KEY=값 (이슈 한 줄 명령에는 환경 변수를 못 넣으므로 인자로):
#   DATA_REPO=<계정>/<저장소> DATA_TOKEN=<읽기 전용 토큰>  데이터 조각을 Hugging Face 의 **비공개** 데이터 저장소에서 받는다.
#     두 값은 실행 명령에만 적는다 — 저장소 · 화면 · 기록 · 결과 어디에도 남기지 않고, 받기 · check 단계에만 환경 변수 (DV_HF_REPO · DV_HF_TOKEN) 로 넘긴다
#   ARMS=<줄 (쉼표)>  LR_ENC · LR_OPEN = lr 에서 고른 값 (run 에서 그 줄을 돌릴 때 꼭). 우리 줄 (tok) 은 고르지 않고 1e-4   LRS=3e-5,1e-4,3e-4 (lr 의 후보)
#   SEED=0 (시작 값의 씨앗 1111 + SEED — 0 = 로컬에서 학습한 최종 모델과 같은 시작 값)   PAR=<같이 돌릴 학습 수>   KEEP_H=3 (이만큼마다 이어 할 수 있는 저장본을 결과 폴더에)
#   WORKERS=8 (학습마다 사진을 읽는 작업자 수)  STALL_MIN=60 (로그가 이만큼 그대로면 멈춘 것으로 보고 끔)  PROGRESS_SEC=1800  RETRY=2 (학습이 죽으면 last.pt 에서 다시)
#   CKPT=keep|none  학습한 가중치 (final.pt) 를 results.zip 에 넣을지 (기본: run 은 keep · 그 밖은 none)   JOB=<결과 폴더 이름>   LINKS=<Drive 파일 ID> (예전 길)
#   (로컬 시험) WORK=<작업 폴더>  PY=<쓸 파이썬>  APP_ROOT=<가짜 /app>  DATA_DIR=<조각이 있는 폴더>  HF_DIR=<HF 캐시>  DEVICE=cuda|cpu  STEPS=<smoke 의 걸음 수 (짝수 · 기본 200)>  LIMIT=<lr 의 사진 수>
# 경로 (H200): /app/scratch/depthvlm_alt = 작업 폴더 (환경 · 캐시 · 코드 · 데이터 · 체크포인트) — 그 안의 home/ 를 HOME 으로 삼아 코드의 ~/data · ~/checkpoints · ~/code 가 맞게 한다.
#   /app/output/<작업>/ = 결과만: logs/ · runs/ (학습 기록 · 검증 채점) · ckpt/ (학습한 가중치) · resume/ (도는 동안: 이어 할 저장본 <태그>_last.zip · 먼저 끝난 학습의 <태그>_final.zip — 모두 끝나면 지움) · results.zip (이것들을 묶은 것)
#   H200 의 기본 작업 폴더는 끝날 때 (실패해도) 통째로 지운다 — 풀어 둔 데이터가 서버에 남지 않게. WORK= 를 준 로컬 시험은 안 지운다.
# 화면 출력 = 짧은 요약 (앞 150 줄 + 끝 50 줄) — 표가 늘 끝에 오게. 이름과 숫자만 찍는다 (이슈 댓글은 공개).
# 실행기 (멈춤 감지 · 환경 · 묶기) 는 앞선 묶음 depthvlm-abl-h200 · depthvlm-ov-h200 의 run.sh 와 같은 코드다.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
REPO=$PWD
MODE=${1:-}
[ $# -gt 0 ] && shift
MODES="check smoke lr run"
[[ " $MODES " == *" $MODE "* ]] && [ -n "$MODE" ] || { echo "!!! 모드: ${MODES// / | } (받은 값: '$MODE'). 사용법은 run.sh 맨 위"; exit 2; }
KEYS="LINKS DATA_REPO DATA_TOKEN WORKERS STALL_MIN PROGRESS_SEC RETRY CKPT JOB WORK PY APP_ROOT DATA_DIR HF_DIR ARMS LR_ENC LR_OPEN LRS PAR SEED KEEP_H DEVICE STEPS LIMIT"
for k in $KEYS; do unset "$k"; done
for a in "$@"; do
  k=${a%%=*}
  if [ "$k" = "$a" ] || [[ " $KEYS " != *" $k "* ]]; then echo "!!! 모르는 인자: ${a%%=*} (KEY=값 꼴, KEY = $KEYS)"; exit 2; fi
  printf -v "$k" '%s' "${a#*=}"
done
INT='^[0-9]+$'; NAME='^[A-Za-z0-9_.+-]+$'; NUM='^[0-9]+(\.[0-9]+)?(e-?[0-9]+)?$'; NUMS='^[0-9.e-]+(,[0-9.e-]+)*$'; ARML='^(enc|open|tok)(,(enc|open|tok))*$'
chk() { [ -z "${!1:-}" ] || [[ ${!1} =~ $2 ]] || { echo "!!! $1=${!1} — 형식이 맞지 않음"; exit 2; }; }
chk WORKERS "$INT"; chk STALL_MIN "$INT"; chk PROGRESS_SEC "$INT"; chk RETRY "$INT"; chk JOB "$NAME"; chk LR_ENC "$NUM"; chk LR_OPEN "$NUM"; chk LRS "$NUMS"; chk PAR "$INT"; chk SEED "$INT"; chk KEEP_H "$INT"; chk STEPS "$INT"; chk LIMIT "$INT"; chk ARMS "$ARML"
[ -z "${LINKS:-}" ] || [[ $LINKS =~ ^[A-Za-z0-9_-]{20,80}$ ]] || { echo "!!! LINKS — Drive 파일 ID 꼴이 아님"; exit 2; }
[ -z "${DATA_REPO:-}${DATA_TOKEN:-}" ] || { [[ ${DATA_REPO:-} =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$ ]] && [[ ${DATA_TOKEN:-} =~ ^hf_[A-Za-z0-9]{20,100}$ ]]; } \
  || { echo "!!! DATA_REPO (<계정>/<저장소>) · DATA_TOKEN (hf_…) — 꼴이 맞지 않음. 둘 다 줘야 한다 (값은 찍지 않는다)"; exit 2; }
unset DV_HF_REPO DV_HF_TOKEN                                      # 받기 · check 단계에만 잠깐 넘기는 값 (hf_on · hf_off). 인자로 준 것만 쓴다
hf_on()  { [ -z "${DATA_REPO:-}" ] || export DV_HF_REPO=$DATA_REPO DV_HF_TOKEN=$DATA_TOKEN; }
hf_off() { unset DV_HF_REPO DV_HF_TOKEN; }
if [ "$MODE" = run ]; then CKPT=${CKPT:-keep}; else CKPT=${CKPT:-none}; fi
case $CKPT in keep|none) ;; *) echo "!!! CKPT = keep | none"; exit 2;; esac
DEVICE=${DEVICE:-cuda}; case $DEVICE in cuda|cpu) ;; *) echo "!!! DEVICE = cuda | cpu"; exit 2;; esac
PAR=${PAR:-1}; [ "$PAR" -ge 1 ] || { echo "!!! PAR 는 1 이상"; exit 2; }
SEED=${SEED:-0}; LRS=${LRS:-3e-5,1e-4,3e-4}; STEPS=${STEPS:-200}; LIMIT=${LIMIT:-20000}; KEEP_H=${KEEP_H:-3}
if [ "$MODE" = run ]; then
  [ -n "${ARMS:-}" ] || { echo "!!! run 은 ARMS=enc | open | tok (쉼표로 여럿) 을 꼭 준다"; exit 2; }
  [[ ",$ARMS," != *,enc,* ]]  || [ -n "${LR_ENC:-}" ]  || { echo "!!! enc 를 돌리려면 LR_ENC=<lr 에서 고른 값>"; exit 2; }
  [[ ",$ARMS," != *,open,* ]] || [ -n "${LR_OPEN:-}" ] || { echo "!!! open 을 돌리려면 LR_OPEN=<lr 에서 고른 값>"; exit 2; }
fi
ARMS=${ARMS:-enc,open}
[ "$MODE" != lr ] || [[ ",$ARMS," != *,tok,* ]] || { echo "!!! lr 은 enc · open 만 — 우리 줄 (tok) 은 학습률을 고르지 않는다 (1e-4)"; exit 2; }
WORKERS=${WORKERS:-8}; STALL_MIN=${STALL_MIN:-60}; PROGRESS_SEC=${PROGRESS_SEC:-1800}; RETRY=${RETRY:-2}
PY=${PY:-}; DATA_DIR=${DATA_DIR:-}; LINKS=${LINKS:-}
STALL=$((STALL_MIN * 60))

# ───────────────────────── 경로 ─────────────────────────
APP=${APP_ROOT:-/app}
if [ -d "$APP" ]; then H200=1; else H200=0; fi
CLEAN=0                                                           # 1 = 끝날 때 작업 폴더를 통째로 지움 (H200 의 기본 작업 폴더일 때만)
if [ -n "${WORK:-}" ]; then OUTROOT=$WORK/output
elif [ $H200 = 1 ]; then WORK=$APP/scratch/depthvlm_alt; OUTROOT=$APP/output; CLEAN=1
else WORK=$REPO/.work; OUTROOT=$REPO/results; fi
[ $H200 = 1 ] && [ -z "${APP_ROOT:-}" ] && OUTROOT=$APP/output
mkdir -p "$WORK" || { echo "!!! 작업 폴더를 못 만듦"; exit 1; }
WORK=$(cd "$WORK" && pwd)
JOB=${JOB:-${MODE}$([ "$MODE" = run ] && echo "_${ARMS//,/}_s${SEED}")_$(date +%m%d_%H%M%S)}
OUTJ=$OUTROOT/$JOB; LOGS=$OUTJ/logs
mkdir -p "$LOGS" || { echo "!!! 결과 폴더를 못 만듦: $OUTJ"; exit 1; }
CONSOLE=$LOGS/console.log
exec > >(tee -a "$CONSOLE" | awk -v HL=150 -v HC=40000 -v TL=50 -v W=400 '
  { if (length($0) > W) $0 = substr($0, 1, W) " …"
    if (!cut && n < HL && c + length($0) + 1 <= HC) { print; fflush(); n++; c += length($0) + 1; next }
    cut = 1; k++; buf[k % TL] = $0 }
  END { if (k > TL) print "[… " (k - TL) " 줄 생략 — 전체는 logs/console.log]"
        for (i = (k > TL ? k - TL + 1 : 1); i <= k; i++) print buf[i % TL] }') 2>&1
TEE=$!
CUR=""; STOP=0; T_START=$(date +%s)
finish() {
  local rc=$? t0 w
  w=$(realpath -m "$WORK")
  if [ "$CLEAN" = 1 ] && [ -d "$w" ] && [[ $(realpath -m "$OUTJ") != "$w"/* ]]; then   # 결과 폴더는 작업 폴더 밖이어야 지운다
    t0=$(date +%s)
    rm -rf --one-file-system -- "${w:?}" 2>/dev/null
    echo "[run] 작업 폴더를 지움 (풀어 둔 데이터 · 받은 묶음 · 환경 · 체크포인트) — $(( $(date +%s) - t0 )) 초 · $([ -e "$w" ] && echo '!!! 일부가 남음' || echo '남은 것 없음')"
  fi
  echo "[run] $(date '+%F %T') 끝 — 모드 $MODE, 종료 코드 $rc, $(( ($(date +%s) - T_START) / 60 )) 분. 결과 $OUTJ"
  exec >&- 2>&-
  wait "$TEE" 2>/dev/null   # H200 의 bash 5.1 은 인자 없는 wait 가 tee 까지 기다려 멈춘다 → PID 를 준다
  exit "$rc"
}
trap finish EXIT
trap 'STOP=1; echo "[run] 멈춤 신호 — 지금 단계를 정리하고 결과를 묶는다"; [ -n "$CUR" ] && kill -TERM "$CUR" 2>/dev/null' TERM INT
SYSPY=$(command -v python3 || echo python3)
SETSID=$(command -v setsid || true)
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
export HF_HOME=${HF_DIR:-$WORK/hf} PIP_CACHE_DIR=$WORK/pip UV_CACHE_DIR=$WORK/uv/cache UV_PYTHON_INSTALL_DIR=$WORK/uv/python XDG_CACHE_HOME=$WORK/cache
export DV_DEVICE=$DEVICE
[ "$DEVICE" = cpu ] && export DV_FP32=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}   # 로컬 흐름 시험 (CPU)
HOMEW=$WORK/home                                                  # 코드가 쓰는 ~ (데이터 · 체크포인트 · 외부 코드가 여기 아래)
mkdir -p "$XDG_CACHE_HOME"
STATE=$WORK/state; mkdir -p "$HOMEW" "$STATE" "$HF_HOME"
under() { local p q; p=$(realpath -m "$1"); q=$(realpath -m "$2"); [ "$p" = "$q" ] || [[ $p == "$q"/* ]]; }
under "$WORK" "$OUTROOT" && { echo "!!! 작업 폴더가 결과 경로 아래 — 중단"; exit 2; }
echo "[run] $(date '+%F %T') 모드 $MODE · $([ $H200 = 1 ] && echo "H200 ($APP)" || echo 로컬) · 커밋 $(git rev-parse --short HEAD 2>/dev/null || echo '?')" \
     "· 작업 폴더 여유 $(df -h "$WORK" 2>/dev/null | awk 'NR==2 {print $4}') · 결과 $OUTJ" \
     "· 데이터 = $([ -n "${DATA_REPO:-}" ] && echo 'Hugging Face' || { [ -n "$LINKS" ] && echo 'Google Drive' || echo '/app/data · DATA_DIR 만'; })$([ "$CLEAN" = 1 ] && echo ' · 끝나면 작업 폴더 지움')"
[ "$MODE" = check ] || echo "[run] $([ "$MODE" = smoke ] && echo "STEPS=$STEPS" || echo "ARMS=$ARMS · PAR=$PAR")$([ "$MODE" = run ] && echo " · LR_ENC=${LR_ENC:--} · LR_OPEN=${LR_OPEN:--} · SEED=$SEED")$([ "$MODE" = lr ] && echo " · LRS=$LRS · LIMIT=$LIMIT") · WORKERS=$WORKERS · STALL_MIN=$STALL_MIN · RETRY=$RETRY · CKPT=$CKPT · DEVICE=$DEVICE"

# ───────────────────────── 단계 실행기: 멈춤 감지 ─────────────────────────
brief_fail() {  # 실패한 로그에서 마지막 예외 한 줄과 위치만 (공개 댓글)
  "$SYSPY" -I -B - "$1" <<'PY'
import re, sys
try:
    L = open(sys.argv[1], errors="replace").read().splitlines()
except OSError:
    sys.exit()
tb = [i for i, x in enumerate(L) if x.startswith("Traceback")]
if not tb:
    for x in [x for x in L if x.strip()][-3:]:
        print("  로그 끝: " + x.strip()[:300])
    sys.exit()
body = L[tb[-1] + 1:]
frames = [re.sub(r'^\s*File "(?:.*/)?([^/"]+)", line (\d+), in (.*)$', r"\1:\2 (\3)", x) for x in body if x.lstrip().startswith('File "')]
exc = [x for x in body if x and not x.startswith((" ", "\t"))]
print("  예외: " + (exc[-1][:300] if exc else "?"))
for f in frames[-4:]:
    print("  위치: " + f[:200])
PY
}
SHOW='^(\[(jobs|sk_alt|점검|표|data|code|weights|env|check)|!!!)'
PROG_LAST=""
run_step() {  # 이름 로그 보이기(show|quiet) 명령… → 종료 코드 (124 = 멈춤 감지로 끔, 130 = 멈춤 신호). 진행 줄 ('남은') 은 PROGRESS_SEC 마다 하나만
  local name=$1 log=$2 show=$3; shift 3
  local tp t=0 idle=0 last=-1 sz rc="" seen n lastshow=0 new prog=""
  [ "$STOP" = 1 ] && { echo "[$name] 건너뜀 (멈춤 신호)"; return 130; }
  touch "$log"; seen=$(wc -l < "$log")
  HOME=$HOMEW $SETSID "$@" >> "$log" 2>&1 < /dev/null &
  tp=$!; CUR=$tp
  while kill -0 "$tp" 2>/dev/null; do
    sleep 5; t=$((t + 5))
    sz=$(stat -c %s "$log" 2>/dev/null || echo 0)
    if [ "$sz" = "$last" ]; then idle=$((idle + 5)); else idle=0; last=$sz; fi
    n=$(wc -l < "$log")
    if [ "$n" -gt "$seen" ]; then
      new=$(tail -n "+$((seen + 1))" "$log" | head -n $((n - seen))); seen=$n
      if [ "$show" = show ]; then
        printf '%s\n' "$new" | grep -aE "$SHOW" | grep -av '남은 ' | cut -c1-400
        prog=$(printf '%s\n' "$new" | grep -a '남은 ' | tail -n 1 | cut -c1-300)
        [ -z "$prog" ] || PROG_LAST=$prog
      fi
    fi
    if [ $((t - lastshow)) -ge "$PROGRESS_SEC" ]; then echo "[$name] $(date +%H:%M) 진행 $((t / 60)) 분 · 로그 변화 없음 $((idle / 60)) 분${PROG_LAST:+ · ${PROG_LAST}}"; lastshow=$t; fi
    if [ "$STOP" = 1 ]; then rc=130; break; fi
    if [ "$idle" -ge "$STALL" ]; then
      echo "[$name] !!! 로그가 ${STALL_MIN} 분 동안 그대로 — 멈춘 것으로 보고 끈다"
      kill -TERM -- "-$tp" 2>/dev/null; kill -TERM "$tp" 2>/dev/null; sleep 30
      kill -KILL -- "-$tp" 2>/dev/null; kill -KILL "$tp" 2>/dev/null; rc=124; break
    fi
  done
  if [ "${rc:-}" = 130 ]; then
    for ((n = 0; n < 120; n += 5)); do kill -0 "$tp" 2>/dev/null || break; sleep 5; done
    kill -KILL -- "-$tp" 2>/dev/null; kill -KILL "$tp" 2>/dev/null
  fi
  wait "$tp" 2>/dev/null; n=$?
  CUR=""; PROG_LAST=""; rc=${rc:-$n}
  [ "$rc" = 0 ] || { echo "[$name] $(date +%H:%M:%S) 실패 — 종료 $rc ($((t / 60)) 분, 기록 ${log#"$OUTJ"/})"; brief_fail "$log"; }
  return "$rc"
}

# ───────────────────────── 준비: 환경 · 외부 코드 · 가중치 ─────────────────────────
UV_VER=0.12.13; PY_VER=3.12.14; PIP_VER=26.2.1   # depthvlm-abl-h200 과 같은 고정 판 (2026-11 · 12 H200 에서 확인)
uv_bin() {
  local u
  for u in "$(command -v uv 2>/dev/null)" "$WORK/uv/pkg/bin/uv"; do
    [ -n "$u" ] && [ -x "$u" ] && [ "$("$u" --version 2>/dev/null | awk '{print $2}')" = "$UV_VER" ] && { echo "$u"; return 0; }
  done
  "$SYSPY" -m pip install -q --upgrade --target "$WORK/uv/pkg" "uv==$UV_VER" >&2 || { echo "!!! [env] uv==$UV_VER 설치 실패" >&2; return 1; }
  [ -x "$WORK/uv/pkg/bin/uv" ] && echo "$WORK/uv/pkg/bin/uv"
}
mkenv_body() {
  local req=$1 E=$2 h=$3 u
  echo "[env] 학습 환경 만들기 ($req)"
  u=$(uv_bin) || return 1
  rm -rf "$E"
  "$u" venv -q -p "$PY_VER" "$E" || { echo "!!! [env] uv venv (Python $PY_VER) 실패"; return 1; }
  env -u PIP_CONSTRAINT -u UV_CONSTRAINT "$u" pip install -q -p "$E/bin/python" "pip==$PIP_VER" || { echo "!!! [env] pip==$PIP_VER 실패"; return 1; }
  env -u PIP_CONSTRAINT -u UV_CONSTRAINT "$E/bin/python" -m pip install -q --no-input -r "$req" || { echo "!!! [env] 패키지 설치 실패"; return 1; }
  "$E/bin/python" -m pip freeze > "$E/freeze.txt" 2>/dev/null
  echo "[env] $("$E/bin/python" -V 2>&1) · $(grep -E '^(torch|transformers)==' "$E/freeze.txt" | tr '\n' ' ')"
  echo "$h" > "$E/.ok"
}
TPY=""
setup_env() {
  local E=$WORK/envs/train h rc a n0 L=$LOGS/setup_env.log
  if [ -n "$PY" ]; then TPY=$PY; echo "[env] 학습 파이썬 (주어진 것)"; return 0; fi
  h=$({ cat envs/train.txt; echo "uv $UV_VER python $PY_VER pip $PIP_VER"; } | sha256sum | cut -c1-16)
  if [ ! -f "$E/.ok" ] || [ "$(cat "$E/.ok")" != "$h" ]; then
    for a in 1 2 3; do
      touch "$L"; n0=$(wc -l < "$L")
      mkenv_body envs/train.txt "$E" "$h" >> "$L" 2>&1; rc=$?
      tail -n "+$((n0 + 1))" "$L" | grep -aE '^\[env\]|^!!!' | tail -n 2
      [ $rc = 0 ] && break
      tail -n "+$((n0 + 1))" "$L" | grep -avE '^\[env\]|^!!!|^[[:space:]]*$' | tail -n 4 | cut -c1-300 | sed 's/^/  로그: /'
      [ $a -lt 3 ] && { echo "[env] 60 초 뒤 다시 ($a/3)"; sleep 60; }
    done
    [ $rc = 0 ] || return 1
  fi
  TPY=$E/bin/python
  mkdir -p "$OUTJ/meta"; cp "$E/freeze.txt" "$OUTJ/meta/pip_freeze.txt" 2>/dev/null
}
setup_all() {
  [ -f "$STATE/.ok_setup" ] && { setup_env >/dev/null; export HF_HUB_OFFLINE=1; return 0; }
  setup_env || { echo "!!! [setup] 환경 실패 — logs/setup_env.log"; return 1; }
  run_step code "$LOGS/setup_code.log" show bash setup/fetch_code.sh "$HOMEW/code" || return 1
  run_step weights "$LOGS/setup_weights.log" show "$TPY" -I -B setup/get_weights.py --only depthvlm || \
    run_step weights "$LOGS/setup_weights.log" show env HF_HUB_DISABLE_XET=1 "$TPY" -I -B setup/get_weights.py --only depthvlm || return 1
  export HF_HUB_OFFLINE=1
  run_step env_check "$LOGS/setup_check.log" show "$TPY" -I -B setup/check.py env || return 1
  touch "$STATE/.ok_setup"
}
data_step() {  # 묶음 종류 (setup/data.json 의 runs: smoke | lr | run)
  local s=(--search)
  [ -d "$APP/data" ] && s+=("$APP/data")
  [ -n "$DATA_DIR" ] && s+=("$DATA_DIR")
  hf_on                                                           # 받는 동안에만 저장소 이름 · 토큰을 넘긴다 (학습 단계에는 안 감)
  run_step data "$LOGS/data.log" show "$SYSPY" -I -B -u setup/get_data.py --kind "$1" --dest "$HOMEW" --dl "$WORK/dl" ${LINKS:+--links "$LINKS"} "${s[@]}"
  local rc=$?
  hf_off
  return $rc
}

# ───────────────────────── 학습 ─────────────────────────
SK=src/scale_keep
ST=one; STBIG=altbig; VL=()                                       # 학습 순서: 본 실행의 373,899 장 · 가장 큰 사진 8 장 · 검증 700 장
[ "$DEVICE" = cpu ] && { ST=altsmall; STBIG=altsmall; VL=(--val_limit 1); }   # 로컬 CPU 흐름 시험은 가장 작은 8 장 · 검증 7 장
CKD=$HOMEW/checkpoints/dvsilog/scale_keep/stage; RUND=$HOMEW/data/dvsilog/scale_keep/stage
JS=""
job() {  # 태그 줄(enc|open|tok) 학습순서 환경("K=V K=V" | "") [학습 인자 …] → JS 에 한 개를 더한다 (환경에 LOG=<이름> 을 주면 로그 이름)
  local tag=$1 arm=$2 st=$3 ev=$4 a e="" l="" x; shift 4
  a="\"--arm\",\"$arm\",\"--stream\",\"$st\",\"--seed\",\"$SEED\",\"--workers\",\"$WORKERS\",\"--sets\",\"val\""
  for x in "$@"; do a+=",\"$x\""; done
  for x in $ev; do if [ "${x%%=*}" = LOG ]; then l=",\"log\":\"${x#*=}\""; else e+="${e:+,}\"${x%%=*}\":\"${x#*=}\""; fi; done
  JS+="${JS:+,}{\"tag\":\"$tag\",\"args\":[$a],\"env\":{$e}$l}"
}
jobs_run() {  # 이름 같이돌릴수 [실행기 인자 …] — JS 에 모은 학습들을 돌리고 비운다
  local name=$1 par=$2 js="[$JS]"; shift 2; JS=""
  run_step "$name" "$LOGS/jobs.log" show "$TPY" -I -B -u $SK/sk_alt_jobs.py --py "$TPY" --par "$par" --retry "$RETRY" --stall_min "$STALL_MIN" --progress_sec "$PROGRESS_SEC" --logdir "$LOGS" --jobs "$js" "$@"
}
keep() {  # 태그 … — 학습 기록 · 검증 채점은 결과 폴더 runs/ 로, final.pt 는 CKPT=keep 이면 ckpt/ 로
  local t
  mkdir -p "$OUTJ/runs"
  for t in "$@"; do
    [ -d "$RUND/$t" ] && cp -r "$RUND/$t" "$OUTJ/runs/"
    if [ "$CKPT" = keep ] && [ -f "$CKD/$t/final.pt" ]; then mkdir -p "$OUTJ/ckpt" && cp "$CKD/$t/final.pt" "$OUTJ/ckpt/$t.pt" || continue; fi
    [ -d "$OUTJ/runs/$t" ] && rm -f "$OUTJ/resume/${t}_final.zip"   # 학습이 끝날 때마다 실행기가 남긴 사본 — 위에서 풀어 둔 꼴로 옮겼으므로 지운다
  done
  return 0
}
same() { run_step "코드 점검" "$LOGS/check_same.log" show "$TPY" -I -B -u $SK/sk_alt_check.py same --cells "$@"; }
pick() {  # 줄 태그 … → 고른 값 · 가장자리 (EDGE = no | low | high)
  local arm=$1; shift
  run_step "학습률 ($arm)" "$LOGS/pick_$arm.log" show "$TPY" -I -B $SK/sk_alt.py pick --name "$arm" --tags "$@" || return 1
  EDGE=$(grep -a '가장자리' "$LOGS/pick_$arm.log" | tail -n 1 | sed 's/.*가장자리 //')
}
zip_results() {
  "$SYSPY" -I -B - "$OUTJ/results.zip" "$OUTJ" <<'PY'
import os, sys, zipfile
dst, root = sys.argv[1], sys.argv[2]
items = []
for d, _, fs in os.walk(root):
    for f in fs:
        p = os.path.join(d, f)
        if not p.startswith(dst):
            items.append((p, os.path.relpath(p, root)))
with zipfile.ZipFile(dst + ".tmp", "w", allowZip64=True) as z:
    for src, arc in items:
        z.write(src, arc, compress_type=zipfile.ZIP_STORED if arc.endswith(".pt") else zipfile.ZIP_DEFLATED)
os.replace(dst + ".tmp", dst)
print(f"[zip] results.zip — 파일 {len(items)} 개, {os.path.getsize(dst) / 2**20:.1f} MiB")
PY
}
fail() { echo "!!! [$MODE] $1"; zip_results; exit 1; }

case "$MODE" in
  check) hf_on; "$SYSPY" -I -B setup/check.py box --app "$APP" --work "$WORK" ${LINKS:+--links "$LINKS"}; rc=$?; hf_off; exit $rc;;
  smoke)
    setup_all || fail "준비 실패"
    data_step smoke || fail "데이터 실패"
    if [ "$DEVICE" = cpu ]; then same 8 10; else same 32 32; fi || fail "코드 점검 실패 — 학습을 걸지 않는다"
    H=$((STEPS / 2))
    for x in tok enc open; do job "sm_$x" "$x" $ST "DV_STOP_AT=$STEPS"; done
    jobs_run "첫 $STEPS 걸음 (하나씩)" 1 || fail "첫 걸음 시험 실패"
    job sm_res enc $ST "DV_STOP_AT=$H DV_SAVE_EVERY=$H LOG=sm_res_a"
    jobs_run "이어 하기 (앞 $H 걸음)" 1 || fail "이어 하기 시험 실패"
    job sm_res enc $ST "DV_STOP_AT=$STEPS DV_SAVE_EVERY=$STEPS LOG=sm_res_b"
    jobs_run "이어 하기 (저장본에서 $STEPS 걸음까지)" 1 || fail "이어 하기 시험 실패"
    for x in enc open tok; do job "sm_big_$x" "$x" $STBIG "" --val_limit 2; done
    jobs_run "가장 큰 사진 + 검증 채점" 1 || fail "가장 큰 사진 시험 실패"
    if [ "$DEVICE" = cuda ]; then
      for x in tok enc open; do job "sm3_$x" "$x" $ST "DV_STOP_AT=$STEPS"; done
      jobs_run "셋을 같이" 3 || echo "!!! 셋을 같이 돌리는 시험 실패 — 하나씩 돌리면 된다"
    fi
    run_step "표" "$LOGS/smoke_report.log" show "$TPY" -I -B $SK/sk_alt_check.py report --steps "$STEPS" || fail "시험 표에 문제"
    keep sm_tok sm_enc sm_open sm_res sm_big_enc sm_big_open sm_big_tok sm3_tok sm3_enc sm3_open
    zip_results;;
  lr)
    setup_all || fail "준비 실패"
    data_step lr || fail "데이터 실패"
    declare -A T
    for x in ${ARMS//,/ }; do T[$x]=""; for l in ${LRS//,/ }; do job "lr_${x}_$l" "$x" $ST "" --limit "$LIMIT" --lr_lora "$l" "${VL[@]}"; T[$x]+=" lr_${x}_$l"; done; done
    jobs_run "학습률 후보" "$PAR" --keep_dir "$OUTJ/resume" --keep_h "$KEEP_H"; rc=$?
    for x in ${ARMS//,/ }; do keep ${T[$x]}; done
    [ $rc = 0 ] || echo "!!! 끝나지 않은 학습이 있음 — 끝난 것만으로 견준다"
    for x in ${ARMS//,/ }; do
      pick "$x" ${T[$x]} || fail "학습률 고르기 실패 ($x)"
      l=""; [ "$EDGE" = low ] && l=1e-5; [ "$EDGE" = high ] && l=1e-3
      if [ -n "$l" ] && [ "$LRS" = 3e-5,1e-4,3e-4 ]; then
        echo "[표] $x: 가장자리 값이 뽑힘 → 바깥 한 칸 ($l) 을 더"
        job "lr_${x}_$l" "$x" $ST "" --limit "$LIMIT" --lr_lora "$l" "${VL[@]}"; T[$x]+=" lr_${x}_$l"
        jobs_run "학습률 후보 더" 1 || echo "!!! $l 이 끝나지 않음"
        keep "lr_${x}_$l"
        pick "$x" ${T[$x]} || fail "학습률 고르기 실패 ($x)"
      fi
    done
    cp "$RUND"/lr_pick_*.json "$OUTJ/runs/" 2>/dev/null
    zip_results;;
  run)
    setup_all || fail "준비 실패"
    data_step run || fail "데이터 실패"
    if [ "$DEVICE" = cpu ]; then same 8 10; else same 32 32; fi || fail "코드 점검 실패 — 학습을 걸지 않는다"
    TG=()
    for x in ${ARMS//,/ }; do
      l=1e-4; [ "$x" = enc ] && l=$LR_ENC; [ "$x" = open ] && l=$LR_OPEN
      job "alt_${x}_s$SEED" "$x" $ST "" --lr_lora "$l" "${VL[@]}"; TG+=("alt_${x}_s$SEED")
    done
    jobs_run "본 학습" "$PAR" --keep_dir "$OUTJ/resume" --keep_h "$KEEP_H"; rc=$?
    keep "${TG[@]}"
    [ $rc = 0 ] || fail "끝나지 않은 학습이 있음 (이어 할 수 있는 저장본은 resume/ 에)"
    run_step "표" "$LOGS/run_report.log" show "$TPY" -I -B $SK/sk_alt.py pick --name run --tags "${TG[@]}"
    zip_results;;
esac
