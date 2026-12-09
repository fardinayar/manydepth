#!/usr/bin/env bash
# One reusable queue. Every model runs through manydepth/train.py -c CONFIG.
set -Eeuo pipefail
repo_root="$(cd "$(dirname "$0")" && pwd)"
cd "$repo_root"
training_python="${MANYDEPTH_PYTHON:-/data/fardin/miniconda3/envs/manydepth/bin/python}"
gpu=0
gpu_explicit=false
list_only=false
detach=false
preflight_only=false
validate_only=false
suite=""
queue_dir="outs/vitb_ablations"
wait_for_gpu=false
minimum_disk_gib=15
tmux_session=vitb_ablations
wait_for_gpu_lock=false
explicit_configs=()
while (($#)); do
    case "$1" in
        --gpu) gpu="$2"; gpu_explicit=true; shift 2 ;;
        --suite) suite="$2"; shift 2 ;;
        --list) list_only=true; shift ;;
        --detach) detach=true; shift ;;
        --preflight-only) preflight_only=true; shift ;;
        --validate-only) validate_only=true; shift ;;
        -h|--help)
            echo "Usage: bash ablation.sh [--gpu 0|1|2] [--suite PLAN.json] [--detach] [--list] [--validate-only] [--preflight-only] [CONFIG ...]"
            exit 0 ;;
        --*) echo "Unknown option: $1" >&2; exit 2 ;;
        *) explicit_configs+=("$1"); shift ;;
    esac
done
case "$gpu" in 0|1|2) ;; *) echo "GPU index must be 0, 1, or 2." >&2; exit 2 ;; esac
run_list="configs/ablations/vitb/run_list.txt"
if [[ -n "$suite" ]]; then
    requested_gpu="$gpu"
    if ! $gpu_explicit; then requested_gpu="auto"; fi
    suite_settings="$("$training_python" - "$suite" "$requested_gpu" <<'PY'
import json,re,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
allowed=p['allowed_gpu_indices']
if not allowed or any(i not in (0,1,2) for i in allowed):
    raise SystemExit('Invalid GPU allowlist in suite')
selected=p['preferred_gpu_index'] if sys.argv[2]=='auto' else int(sys.argv[2])
if selected not in allowed:
    raise SystemExit('Physical GPU '+str(selected)+' is not allowed by this suite')
print(p['run_list'])
print(p['output_dir'])
print(selected)
print('true' if p.get('wait_for_gpu',False) else 'false')
minimum=p.get('minimum_free_disk_gib',15)
if not isinstance(minimum,int) or minimum<5:
    raise SystemExit('Minimum disk reserve must be at least 5 GiB')
print(minimum)
session=p.get('tmux_session','vitb_ablations')
if not isinstance(session,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',session):
    raise SystemExit('Invalid tmux session name in suite')
print(session)
print('true' if p.get('wait_for_gpu_lock',False) else 'false')
PY
)"
    mapfile -t suite_fields <<<"$suite_settings"
    run_list="${suite_fields[0]}"
    queue_dir="${suite_fields[1]}"
    gpu="${suite_fields[2]}"
    wait_for_gpu="${suite_fields[3]}"
    minimum_disk_gib="${suite_fields[4]}"
    tmux_session="${suite_fields[5]}"
    wait_for_gpu_lock="${suite_fields[6]}"
elif [[ "$gpu" == 2 ]]; then
    echo "GPU 2 is excluded from the historical single-seed queue; use an explicitly authorized suite." >&2
    exit 2
fi
verify_suite() {
    if [[ -z "$suite" ]]; then return; fi
    "$training_python" - "$suite" <<'PY'
import hashlib,json,sys
from pathlib import Path
plan=json.loads(Path(sys.argv[1]).read_text())
for filename,expected in plan['source_sha256'].items():
    path=Path(filename)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'Source/config mismatch: {filename}; ask the user before changing the comparison')
PY
}
read_configs() {
    if (("${#explicit_configs[@]}")); then
        configs=("${explicit_configs[@]}")
    else
        mapfile -t configs < <(sed '/^[[:space:]]*#/d; /^[[:space:]]*$/d' "$run_list")
    fi
}
read_configs
resolve_config() {
    resolved="$("$training_python" manydepth/train.py -c "$1" --validate-config)"
    "$training_python" -c '
import json,sys
from pathlib import Path
c=json.load(sys.stdin)
plan=json.loads(Path(sys.argv[1]).read_text()) if sys.argv[1] else {}
resolution=plan.get("input_resolution",[182,630])
encoder=plan.get("depth_anything_encoder","vitb")
if encoder not in {"vits","vitb"}:
    raise SystemExit("Unsupported suite backbone; ask the user")
backbone_name={"vits":"ViT-S","vitb":"ViT-B"}[encoder]
if c["depth_anything_encoder"]!=encoder or [c["height"],c["width"]]!=resolution:
    raise SystemExit("Config does not match the requested "+backbone_name+" resolution; ask the user")
seed=c["pytorch_random_seed"]
if not isinstance(seed,int) or seed<1 or c["dataloader_seed"]!=seed:
    raise SystemExit("Training and data-loader seeds must be the same positive integer")
if c["batch_size"]*c["gradient_accumulation_steps"]!=12:
    raise SystemExit("Effective batch size mismatch; ask the user")
if sys.argv[1]:
    expected=plan["resolved_configs"].get(sys.argv[2])
    if expected!=c:
        raise SystemExit("Resolved config differs from the reviewed suite: "+sys.argv[2])
root=Path(c["log_dir"])/c["model_name"]
print(c["model_name"],root,root/"models"/("weights_"+str(c["num_epochs"]-1)),sep="|")
' "$suite" "$1" <<<"$resolved"
}
if $list_only; then
    for config in "${configs[@]}"; do
        printf '%s -u manydepth/train.py -c %s\n' "$training_python" "$config"
    done
    exit 0
fi
if $validate_only; then
    verify_suite
    for config in "${configs[@]}"; do resolve_config "$config"; done
    exit 0
fi
if $detach; then
    arguments=(--gpu "$gpu")
    if [[ -n "$suite" ]]; then arguments+=(--suite "$suite"); fi
    if $preflight_only; then arguments+=(--preflight-only); fi
    arguments+=("${explicit_configs[@]}")
    tmux -L codex_vitb_ablations -f /dev/null new-session -d -s "$tmux_session" \
        -c "$repo_root" bash "$repo_root/ablation.sh" "${arguments[@]}"
    echo "Started sequential ablation queue. Status: $queue_dir/queue_status.json"
    exit 0
fi
mkdir -p "$queue_dir/logs"
exec 9>"$queue_dir/queue.lock"
if ! flock -n 9; then
    echo "Another ablation queue is already running." >&2
    exit 1
fi
current_config=""
current_model=""
current_pid=""
gpu_uuid=""
current_boundary=""
update_status() {
    "$training_python" - "$queue_dir/queue_status.json" "$1" "$current_model" "$current_config" \
        "$current_pid" "$gpu" "$gpu_uuid" "$suite" "$current_boundary" <<'PY'
import json,os,sys,time
from pathlib import Path
path=Path(sys.argv[1])
state,model,config,pid,gpu,uuid,suite,boundary=sys.argv[2:]
data=json.loads(path.read_text()) if path.exists() else {"completed_runs":[]}
data.setdefault('completed_boundary_evaluations',[])
if state=="run_complete":
    if model not in data["completed_runs"]:
        data["completed_runs"].append(model)
    state="queued"
if state=="boundary_complete":
    if boundary not in data['completed_boundary_evaluations']:
        data['completed_boundary_evaluations'].append(boundary)
    state='queued'
data.update(state=state,active_model=model or None,config=config or None,
            child_pid=int(pid) if pid else None,physical_gpu=int(gpu),
            gpu_uuid=uuid or None,suite=suite or None,
            active_boundary_pair=boundary or None,updated_at_unix=time.time())
if suite:
    plan=json.loads(Path(suite).read_text())
    data['additional_runs']=len(plan['resolved_configs'])
    data['total_seeds']=plan['total_seeds']
    data['minimum_free_disk_gib']=plan.get('minimum_free_disk_gib',15)
temporary=path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(data,indent=2)+"\n")
temporary.replace(path)
PY
}
on_error() {
    code=$?
    trap - ERR
    if [[ -f "$queue_dir/stop_after_current" ]]; then
        update_status stopped || true
    else
        update_status needs_input || true
    fi
    echo "Queue stopped (exit $code): $current_config. Inspect its log; ask the user before changing the comparison." >&2
    exit "$code"
}
trap on_error ERR
evaluate_ready_pairs() {
    if [[ -z "$suite" ]] || $preflight_only; then return; fi
    boundary_rows="$("$training_python" - "$suite" <<'PY'
import json,sys
from pathlib import Path
plan=json.loads(Path(sys.argv[1]).read_text())
available_configs={**plan.get('reference_configs',{}),**plan['resolved_configs']}
for pair in plan.get('boundary_pairs',[]):
    paths=[pair.get('first_config',pair.get('with_head_config')),
           pair.get('second_config',pair.get('without_head_config'))]
    configs=[available_configs[p] for p in paths]
    finals=[Path(c['log_dir'])/c['model_name']/'models'/('weights_'+str(c['num_epochs']-1)) for c in configs]
    if all(all((p/f).is_file() for f in ('encoder.pth','depth.pth','multi_eigen_benchmark_metric_errors.npy','multi_eigen_benchmark_errors.npy')) for p in finals):
        print(pair['id'],*paths,pair['output'],pair.get('comparison','head'),sep='|')
PY
)"
    if [[ -z "$boundary_rows" ]]; then return; fi
    while IFS='|' read -r pair_name head_config no_head_config boundary_output comparison; do
        current_boundary="$pair_name"
        verify_suite
        if ! "$training_python" - "$boundary_output/report.json" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(1)
r=json.loads(p.read_text())
raise SystemExit(0 if r.get('paired_images')==652 and len(r.get('summary',[]))==2 else 1)
PY
        then
            printf 'BOUNDARIES: %s\n' "$pair_name"
            "$training_python" -u manydepth/evaluate_vitb_ablation.py --phase lowres \
                --gpu-uuid "$gpu_uuid" --first-config "$head_config" \
                --second-config "$no_head_config" --comparison "$comparison" --output "$boundary_output" \
                >"$queue_dir/logs/$pair_name.boundary.log" 2>&1 &
            current_pid=$!
            update_status boundary_evaluation
            wait "$current_pid"
            current_pid=""
        fi
        update_status boundary_complete
        current_boundary=""
    done <<<"$boundary_rows"
}
check_gpu() {
    "$training_python" - "$gpu" "$suite" <<'PY'
import csv,json,subprocess,sys
from pathlib import Path
index=int(sys.argv[1])
plan=json.loads(Path(sys.argv[2]).read_text()) if sys.argv[2] else {}
if index not in (0,1,2):
    raise SystemExit("Unsupported GPU index")
ids="0,1,2" if index==2 else "0,1"
result=subprocess.check_output(["nvidia-smi","--id="+ids,
    "--query-gpu=index,name,uuid,memory.total,memory.free",
    "--format=csv,noheader,nounits"],text=True)
cards={}
for row in csv.reader(result.splitlines()):
    i,name,uuid,total,free=(s.strip() for s in row)
    cards[int(i)]=(name,int(total),uuid,int(free))
if not {0,1,index}.issubset(cards) or any(cards[i][:2]!=cards[0][:2] for i in (1,index)):
    raise SystemExit("Allowed GPUs do not match; ask the user")
if cards[index][3]<20000:
    print(f'Physical GPU {index} has {cards[index][3]} MiB free; waiting for at least 20000 MiB.',file=sys.stderr)
    raise SystemExit(75)
if plan.get('require_idle_gpu',False):
    active=subprocess.check_output(['nvidia-smi','--id='+str(index),
        '--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    if any(row and row[0].strip()==cards[index][2] for row in csv.reader(active.splitlines())):
        print(f'Physical GPU {index} has an active compute process; waiting for an empty GPU.',file=sys.stderr)
        raise SystemExit(75)
print(cards[index][2])
PY
}
await_gpu() {
    local candidate code
    while true; do
        if candidate="$(check_gpu)"; then
            printf '%s\n' "$candidate"
            return 0
        else
            code=$?
        fi
        if ! $wait_for_gpu || [[ "$code" != 75 ]]; then return "$code"; fi
        update_status waiting_for_gpu
        if [[ -f "$queue_dir/stop_after_current" ]]; then return 130; fi
        sleep 30
        verify_suite
    done
}
verify_suite
exec 8>"outs/.vitb_gpu_${gpu}.lock"
if ! flock -n 8; then
    if $wait_for_gpu_lock; then
        update_status waiting_for_gpu_lock
        echo "Waiting for the current queue on physical GPU $gpu to finish."
        flock 8
    else
        echo "Another ablation queue already owns physical GPU $gpu." >&2
        exit 1
    fi
fi
if (( ${#configs[@]} )); then
    current_config="${configs[0]}"
    initial_info="$(resolve_config "$current_config")"
    IFS='|' read -r current_model run_dir final_dir <<<"$initial_info"
fi
gpu_uuid="$(await_gpu)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export MPLCONFIGDIR=/tmp/manydepth_matplotlib
declare -A handled=()
while true; do
    if [[ -f "$queue_dir/stop_after_current" ]]; then
        update_status stopped
        echo "Stopped before starting another run."
        exit 0
    fi
    # Read pending configs again after each run so scope can be reduced safely.
    read_configs
    selected=""
    for config in "${configs[@]}"; do
        if [[ -z "${handled[$config]+done}" ]]; then selected="$config"; break; fi
    done
    if [[ -z "$selected" ]]; then break; fi
    current_config="$selected"
    verify_suite
    info="$(resolve_config "$current_config")"
    IFS='|' read -r current_model run_dir final_dir <<<"$info"
    current_pid=""
    if [[ -d "$final_dir" ]]; then
        if [[ -f "$final_dir/depth.pth" && -f "$final_dir/encoder.pth" && -f "$final_dir/multi_eigen_benchmark_metric_errors.npy" ]]; then
            echo "SKIP complete: $current_model"
            handled["$current_config"]=1
            update_status run_complete
            evaluate_ready_pairs
            continue
        fi
        echo "Partial final checkpoint at $final_dir; ask the user before resuming." >&2
        false
    fi
    now_uuid="$(await_gpu)"
    if [[ "$now_uuid" != "$gpu_uuid" ]]; then
        echo "GPU identity changed; ask the user." >&2
        false
    fi
    mkdir -p "$run_dir"
    available_kib="$(df -Pk "$run_dir" | awk 'NR==2 {print $4}')"
    if ((available_kib<minimum_disk_gib*1048576)); then
        echo "Less than $minimum_disk_gib GiB disk space remains; ask the user." >&2
        false
    fi
    update_status preflight
    printf 'PREFLIGHT: %s -u manydepth/train.py -c %s --preflight\n' "$training_python" "$current_config"
    "$training_python" -u manydepth/train.py -c "$current_config" --preflight \
        >"$queue_dir/logs/$current_model.preflight.log" 2>&1
    if [[ -n "$suite" ]]; then
        "$training_python" - "$suite" "$current_config" "$run_dir/preflight.json" <<'PY'
import json,sys
from pathlib import Path
plan=json.loads(Path(sys.argv[1]).read_text())
reference_path=plan.get('preflight_references',{}).get(sys.argv[2])
if reference_path:
    reference=json.loads(Path(reference_path).read_text())
    current=json.loads(Path(sys.argv[3]).read_text())
    reference_models=reference.get('shared_model_sha256',reference.get('initialization',{}).get('shared_model_sha256'))
    if reference_models!=current['shared_model_sha256']:
        raise SystemExit('Initial weights differ from the matched reference run; ask the user')
    if any(reference['first_batch_sha256'].get(k)!=v for k,v in current['first_batch_sha256'].items()):
        raise SystemExit('First batch differs from the matched reference run; ask the user')
    audit={'reference':reference_path,'initial_weights_match':True,'first_batch_matches':True,
           'ssi_patch_size':current['ssi_patch_size'],'ssi_coefficient':current['ssi_coefficient'],
           'gps_filter_low_motion':current.get('gps_filter_low_motion'),
           'gps_log_residual_clip':current.get('gps_log_residual_clip')}
    Path(sys.argv[3]).with_name('comparison_preflight.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Matched reference initialization and first batch verified.',flush=True)
PY
    fi
    if ! $preflight_only; then
        verify_suite
        printf 'TRAIN: %s -u manydepth/train.py -c %s\n' "$training_python" "$current_config"
        "$training_python" -u manydepth/train.py -c "$current_config" \
            >"$queue_dir/logs/$current_model.train.log" 2>&1 &
        current_pid=$!
        update_status training
        wait "$current_pid"
        current_pid=""
        [[ -f "$final_dir/depth.pth" && -f "$final_dir/multi_eigen_benchmark_metric_errors.npy" ]]
        update_status run_complete
        evaluate_ready_pairs
    fi
    handled["$current_config"]=1
done
current_model=""
current_config=""
current_pid=""
if ! $preflight_only && [[ -n "$suite" ]]; then
    has_summary="$("$training_python" -c 'import json,sys;p=json.load(open(sys.argv[1]));print("yes" if p.get("summary_groups") or p.get("summary_plan") else "no")' "$suite")"
    if [[ "$has_summary" == yes ]]; then
        # Training is finished on this worker; aggregation does not reserve a GPU.
        exec 8>&-
        while true; do
            if summary_plan="$("$training_python" - "$suite" <<'PY'
import json,sys
from pathlib import Path
plan=json.loads(Path(sys.argv[1]).read_text())
pending=[]
for filename in plan.get('summary_wait_for_queues',[]):
    path=Path(filename)
    status=json.loads(path.read_text()) if path.is_file() else {}
    state=status.get('state')
    if state in ('needs_input','stopped'):
        raise SystemExit(f'Other worker did not complete: {filename} ({state})')
    if state!='complete':
        pending.append(filename)
if pending:
    raise SystemExit(75)
print(plan.get('summary_plan',sys.argv[1]))
PY
)"; then break
            else code=$?
            fi
            if [[ "$code" != 75 ]]; then false; fi
            update_status waiting_for_other_queues
            if [[ -f "$queue_dir/stop_after_current" ]]; then
                update_status stopped
                exit 0
            fi
            sleep 30
            verify_suite
        done
        verify_suite
        update_status summarizing
        "$training_python" -u manydepth/evaluate_vitb_ablation.py --summarize-suite "$summary_plan" \
            >"$queue_dir/logs/summary.log" 2>&1
    fi
fi
if $preflight_only; then update_status preflight_complete; else update_status complete; fi
echo "Ablation queue complete."
