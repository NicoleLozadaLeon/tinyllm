"""Writes notebooks/tinyllm_colab.ipynb: the cells that reproduce every step and every table.

  python notebooks/make_notebook.py
"""
import json
import pathlib

CELLS = [
    ("md", "# TinyLLM on Colab\nRuntime -> Change runtime type -> **T4 GPU**. Every session: run H1 to H3, then H4b "
           "(or H4 the first time). Fill in the three variables of H0 once."),
    ("md", "## H0 · Your data (edit once)"),
    ("code", """GITHUB_USER = "<your-github-user>"     # the owner of the repository
GIT_NAME = "<your name>"                # name and email for the commits made from Colab
GIT_EMAIL = "<your GitHub email>"
BRANCH = "final-project\""""),
    ("md", "## H1 · GPU and tools"),
    ("code", """!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
!nvcc --version | tail -2; cmake --version | head -1; nproc
!which nsys ncu compute-sanitizer || echo "some Nsight tool is missing (see H12)\""""),
    ("md", "## H2 · Drive and variables"),
    ("code", """from google.colab import drive
drive.mount("/content/drive")
import os
DRIVE = "/content/drive/MyDrive/tinyllm"
REPO = "/content/tinyllm"
os.environ.update(DRIVE=DRIVE, REPO=REPO, TINYLLM_EXPORT=f"{DRIVE}/export", TINYLLM_MACHINE="colab-t4",
                  TINYLLM_CORPUS=f"{DRIVE}/data/corpus.txt")
for d in ["data", "tokenizer", "runs", "export", "results", "nsys", "logs"]:
    os.makedirs(f"{DRIVE}/{d}", exist_ok=True)"""),
    ("md", "## H3 · Clone or update the repo (the token is never printed)\n"
           "Secret `GH_TOKEN` (fine-grained, Contents read/write, only this repo) in the key icon."),
    ("code", """import subprocess
from google.colab import userdata
token = userdata.get("GH_TOKEN")

def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    print((r.stdout + r.stderr).replace(token, "***"))
    if r.returncode:
        raise RuntimeError("git failed (output above, token hidden)")

if not os.path.exists(REPO):
    git("clone", "-b", BRANCH, f"https://x-access-token:{token}@github.com/{GITHUB_USER}/tinyllm.git", REPO)
else:
    git("-C", REPO, "pull", "--ff-only")
git("-C", REPO, "config", "user.name", GIT_NAME)
git("-C", REPO, "config", "user.email", GIT_EMAIL)
git("-C", REPO, "log", "--oneline", "-3")"""),
    ("md", "## H4a · First build: only the first errors (run this until it compiles)\n"
           "The full output goes to `MyDrive/tinyllm/logs/` as .txt files (readable from Drive)."),
    ("code", """%%bash
cd $REPO
L=$DRIVE/logs; mkdir -p $L
{ echo "commit $(git log -1 --format='%h %s')"; date -u; } > $L/build_cpu.txt
cp $L/build_cpu.txt $L/build_gpu.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >> $L/build_cpu.txt 2>&1
cmake --build build -j 2 -- -k >> $L/build_cpu.txt 2>&1 && echo "CPU BUILD OK" | tee -a $L/build_cpu.txt \\
  || { echo "CPU BUILD FAILED" | tee -a $L/build_cpu.txt; grep "error" $L/build_cpu.txt | grep -v "^gmake" | sort -u | head -40; }
cmake -S . -B build-gpu -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release >> $L/build_gpu.txt 2>&1
cmake --build build-gpu -j 2 -- -k >> $L/build_gpu.txt 2>&1 && echo "GPU BUILD OK" | tee -a $L/build_gpu.txt \\
  || { echo "GPU BUILD FAILED" | tee -a $L/build_gpu.txt; grep "error" $L/build_gpu.txt | grep -v "^gmake" | sort -u | head -40; }"""),
    ("md", "## H4 · Build and test (CPU build, TSan, GPU build, compute-sanitizer)"),
    ("code", """%%bash
cd $REPO
bash tools/env.sh | tee $DRIVE/results/env_$(date +%Y%m%d_%H%M).txt
mkdir -p $DRIVE/logs
{ echo "commit $(git log -1 --format='%h %s')"; date -u; } > $DRIVE/logs/run_all_tests.txt
bash run_all_tests.sh >> $DRIVE/logs/run_all_tests.txt 2>&1; echo "exit code $?" >> $DRIVE/logs/run_all_tests.txt
grep -E "^==|FAIL|PASSED|SKIP|Error|error|exit code" $DRIVE/logs/run_all_tests.txt | head -80"""),
    ("md", "## H4b · Later sessions: rebuild the GPU build only (fast)"),
    ("code", """%%bash
cd $REPO
cmake -S . -B build-gpu -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build-gpu -j 2 2>&1 | grep -m 8 -B 2 -A 8 "error" || echo "GPU BUILD OK\""""),
    ("md", "## H5 · Corpus, tokenizer, train.bin / val.bin"),
    ("code", """%%bash
cd $REPO
[ -f $DRIVE/data/corpus.txt ] || python tools/get_corpus.py $DRIVE/data/corpus.txt
for m in 256 512 768; do
  ./build-gpu/tok_train --corpus $DRIVE/data/corpus.txt --merges $m --impl gpu --out $DRIVE/tokenizer/merges_$m.txt
done
cp $DRIVE/tokenizer/merges_768.txt $DRIVE/tokenizer/merges.txt
./build-gpu/tok_encode --merges $DRIVE/tokenizer/merges.txt --in $DRIVE/data/corpus.txt \\
    --train $DRIVE/data/train.bin --val $DRIVE/data/val.bin --val-frac 0.1"""),
    ("md", "## H6 · Train in the background (or resume)"),
    ("code", """%%bash
cd $REPO/reference
pip -q install tokenizers
RESUME=""; [ -f $DRIVE/runs/run1/ckpt.pt ] && RESUME="--resume"
nohup python -u train.py --data $DRIVE/data --out $DRIVE/runs/run1 --vocab-size 1024 --steps 750 $RESUME \\
    > $DRIVE/runs/run1.log 2>&1 &
echo started"""),
    ("code", "!tail -3 $DRIVE/runs/run1/losses.csv; tail -3 $DRIVE/runs/run1.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"),
    ("md", "## H7 · Exports (random ones at once; trained when the training ends)"),
    ("code", """%%bash
cd $REPO/reference
E=$DRIVE/export
python export.py --format > $E/FORMAT.txt
PYTHONUNBUFFERED=1 nohup bash -c '
export_one() { python export.py "$@" && python ref_to_txt.py "${@: -1}/reference.json" "${@: -1}/reference.txt"; }
export_one --random --out '$E'/start_random
for cfg in "512 6 8" "768 6 12" "1024 6 16" "1024 12 16"; do
  set -- $cfg
  export_one --random --d-model $1 --layers $2 --heads $3 --context 2048 --out '$E'/scale_${1}x${2}
done
export_one --random --d-model 1024 --layers 12 --heads 16 --context 2048 --window 128 --out '$E'/scale_1024x12_w128
' > $E/exports.log 2>&1 &
echo started"""),
    ("code", """%%bash
cd $REPO/reference
python export.py --ckpt $DRIVE/runs/run1/ckpt.pt --prompts $DRIVE/data/val.bin --out $DRIVE/export/trained
python ref_to_txt.py $DRIVE/export/trained/reference.json $DRIVE/export/trained/reference.txt"""),
    ("md", "## H8 · PyTorch baselines"),
    ("code", """%%bash
cd $REPO/reference
E=$DRIVE/export; R=$DRIVE/results
python bench_torch.py --trained $E/trained/model.pt --scale $E/scale_1024x12/model.pt \\
    --corpus $DRIVE/data/corpus.txt --device cuda --csv $R/torch_gpu.csv | tee $R/torch_gpu.log
python bench_torch.py --trained $E/trained/model.pt --scale $E/scale_1024x12/model.pt \\
    --device cpu --threads 2 --no-compile --only S1,S3,S5,S7 --runs 3 --csv $R/torch_cpu2.csv | tee $R/torch_cpu2.log"""),
    ("md", "## H9 · Reference tests on every export"),
    ("code", """%%bash
cd $REPO
TINYLLM_REF=start_random,trained,scale_512x6,scale_1024x12,scale_1024x12_w128 TINYLLM_CPU_MAX_PROMPT=128 \\
    ./build-gpu/test_reference | tee $DRIVE/results/test_reference.txt | grep -v "^PASS" """),
    ("md", "## H10-0 · Before measuring again after a kernel change (run once)\n"
           "Moves the old CSVs to `results/archive_<date>/` and copies back only the CPU rows (the CPU code did "
           "not change), so H10 measures only the GPU. Skip it the very first time."),
    ("code", """%%bash
R=$DRIVE/results; A=$R/archive_$(date +%Y%m%d_%H%M); mkdir -p $A
mv $R/bench_*.csv $R/scoreboard_ours.csv $A/ 2>/dev/null
for f in bench_kernels.csv bench_prefill.csv bench_decode.csv; do
  if [ -f $A/$f ]; then awk -F, 'NR == 1 || $2 ~ /^cpu/' $A/$f > $R/$f; fi
done
ls $A; wc -l $R/bench_*.csv"""),
    ("md", "## H10 · Our benchmarks (each writes results/bench_*.csv and, with --scenario, the scoreboard)\n"
           "`CPU=\"\"` keeps the CPU rows that H10-0 copied back; `CPU=cpu-mt` measures the CPU again (about 40 min more)."),
    ("code", """%%bash
cd $REPO
E=$DRIVE/export; R=$DRIVE/results; B=./build-gpu; SB="--scoreboard $R/scoreboard_ours.csv"
CPU=""   # "" = keep the CPU rows of H10-0; cpu-mt = measure the CPU again
ALL="--impls ${CPU:+cpu-seq,cpu-mt,}gpu-naive,gpu-opt"
rm -f $R/scoreboard_ours.csv
# 6.2.1 kernel by kernel (+ S4 attention, S5 sampling)
$B/bench_kernels --only layernorm,linear,gelu,conv --sizes 1,8,32,128,512,2048 --d 1024 $ALL --csv $R/bench_kernels.csv
$B/bench_kernels --only attention --sizes 512,1024,2048 --d 1024 --heads 16 --windows 0,128 \\
    --impls ${CPU:+cpu-mt,}gpu-naive,gpu-opt --runs 10 --csv $R/bench_kernels.csv --scenario-scoreboard $R/scoreboard_ours.csv
$B/bench_kernels --only attention-decode --sizes 128,512,2048 --d 1024 --heads 16 --batch 16 $ALL --csv $R/bench_kernels.csv
$B/bench_kernels --only sample --sizes 1,64 $ALL --csv $R/bench_kernels.csv --scenario-scoreboard $R/scoreboard_ours.csv
# 6.2.2 prefill (+ S3)
for impl in $CPU gpu-naive gpu-opt; do
  $B/bench_prefill --weights $E/trained/weights.bin --impl $impl --prompts 32,128,256 --csv $R/bench_prefill.csv
  $B/bench_prefill --weights $E/scale_1024x12/weights.bin --impl $impl --prompts 32,128,512,2048 \\
      --runs $([ $impl = cpu-mt ] && echo 3 || echo 10) --csv $R/bench_prefill.csv --scenario S3 $SB
done
# 6.2.3 decode (+ S1, S2), with and without KV cache, with and without window
for impl in $CPU gpu-naive gpu-opt; do
  $B/bench_decode --weights $E/trained/weights.bin --impl $impl --contexts 32,256 --batch 1 --top-p 0.9 \\
      --csv $R/bench_decode.csv --scenario S1 $SB
done
for impl in gpu-naive gpu-opt; do
  $B/bench_decode --weights $E/scale_1024x12/weights.bin --impl $impl --contexts 2048 --batch 1,16 --top-p 0.9 \\
      --csv $R/bench_decode.csv --scenario S2 $SB
  $B/bench_decode --weights $E/scale_1024x12/weights.bin --impl $impl --contexts 128,512,2048 --batch 1 --top-p 0.9 \\
      --csv $R/bench_decode.csv
  $B/bench_decode --weights $E/scale_1024x12/weights.bin --window 128 --impl $impl --contexts 128,512,2048 \\
      --batch 1 --top-p 0.9 --csv $R/bench_decode.csv
  $B/bench_decode --weights $E/scale_1024x12/weights.bin --impl $impl --contexts 128,512 --no-cache --runs 3 \\
      --csv $R/bench_decode.csv
done"""),
    ("code", """%%bash
cd $REPO
E=$DRIVE/export; R=$DRIVE/results; B=./build-gpu; SB="--scoreboard $R/scoreboard_ours.csv"
# 6.2.4 batching and 6.2.6 concurrency (+ S7)
$B/bench_server --weights $E/trained/weights.bin --impl gpu-opt --max-batch 1,4,16,64 --clients 16 --requests 4 \\
    --top-p 0.9 --runs 10 --csv $R/bench_server.csv
$B/bench_server --weights $E/trained/weights.bin --impl gpu-opt --max-batch 16 --clients 1,4,16 --requests 4 \\
    --metrics atomic,mutex --top-p 0.9 --runs 10 --csv $R/bench_server.csv
$B/bench_server --weights $E/trained/weights.bin --impl gpu-opt --max-batch 16 --clients 16 --requests 1 \\
    --top-p 0.9 --runs 10 --scenario S7 $SB
# 6.2.5 tokenizer (+ S6)
$B/bench_tokenizer --corpus $DRIVE/data/corpus.txt --merges-list 256,512,768 --impls seq,mt,gpu --threads 2 \\
    --runs 3 --csv $R/bench_tokenizer.csv --scenario S6 $SB"""),
    ("md", "## H10b · More measurements (each cell saves to Drive as it goes)\n"
           "1) CPU-seq end to end and the CPU-mt thread sweep (trained model, about 15 min)"),
    ("code", """%%bash
cd $REPO
E=$DRIVE/export; R=$DRIVE/results; B=./build-gpu
# cpu-mt with --threads 1 is CPU-seq (the engine calls itself cpu-seq); threads 2 is already in H10
for t in 1 4; do
  $B/bench_prefill --weights $E/trained/weights.bin --impl cpu-mt --threads $t --prompts 32,128,256 --csv $R/bench_prefill.csv
  $B/bench_decode --weights $E/trained/weights.bin --impl cpu-mt --threads $t --contexts 32,256 --batch 1 --top-p 0.9 \\
      --csv $R/bench_decode.csv
done
$B/bench_kernels --only linear,attention --sizes 128,512 --d 1024 --heads 16 --windows 0 --impls cpu-mt --threads 4 \\
    --runs 5 --csv $R/bench_kernels.csv
$B/bench_tokenizer --corpus $DRIVE/data/corpus.txt --merges-list 256,512,768 --impls mt --threads 4 --runs 3 \\
    --csv $R/bench_tokenizer.csv"""),
    ("md", "2) CPU-seq prefill on the 1024x12 model (long: about 25 min; prompt 2048 takes 3 min per run)"),
    ("code", """%%bash
cd $REPO
E=$DRIVE/export; R=$DRIVE/results; B=./build-gpu
$B/bench_prefill --weights $E/scale_1024x12/weights.bin --impl cpu-mt --threads 1 --prompts 32,128,512,2048 \\
    --runs 3 --warmup 1 --csv $R/bench_prefill.csv"""),
    ("md", "3) Prefill and decode against model size: 512x6, 768x6, 1024x6 (1024x12 is in H10)"),
    ("code", """%%bash
cd $REPO
E=$DRIVE/export; R=$DRIVE/results; B=./build-gpu
for m in 512x6 768x6 1024x6; do
  for impl in gpu-naive gpu-opt; do
    $B/bench_prefill --weights $E/scale_$m/weights.bin --impl $impl --prompts 32,128,512,2048 --csv $R/bench_prefill.csv
    $B/bench_decode --weights $E/scale_$m/weights.bin --impl $impl --contexts 128,512,2048 --batch 1 --top-p 0.9 \\
        --csv $R/bench_decode.csv
  done
  $B/bench_prefill --weights $E/scale_$m/weights.bin --impl cpu-mt --prompts 32,128,512 --runs 3 --warmup 1 \\
      --csv $R/bench_prefill.csv
done"""),
    ("md", "4) GPU-opt one optimization at a time: the GEMM (naive, 16x16 tiles, corner turning, 64x64 + 4x4, "
           "fused epilogue) and attention prefill (naive, flash v1 16 rows, flash v2 64 rows)"),
    ("code", """%%bash
cd $REPO
R=$DRIVE/results; B=./build-gpu
$B/bench_kernels --only linear-steps --sizes 128,512,2048 --d 1024 --runs 10 --csv $R/bench_steps.csv
$B/bench_kernels --only attention-steps --sizes 512,1024,2048 --d 1024 --heads 16 --windows 0,128 --runs 10 \\
    --csv $R/bench_steps.csv"""),
    ("md", "## H11 · Figures and scoreboard"),
    ("code", """%%bash
cd $REPO
python tools/plots.py report/figures $DRIVE/results/bench_*.csv
python tools/scoreboard.py $DRIVE/results/torch_gpu.csv $DRIVE/results/scoreboard_ours.csv > report/scoreboard.md
cat report/scoreboard.md"""),
    ("md", "## H12 · Nsight Systems, Nsight Compute, compute-sanitizer"),
    ("code", """%%bash
cd $REPO
E=$DRIVE/export; N=$DRIVE/nsys
which nsys || (apt-get -qq update && apt-get -qq install -y nsight-systems-cli || echo "install nsys by hand")
nsys profile --stats=true --trace=cuda,nvtx -o $N/one_request --force-overwrite true \\
    ./build-gpu/serve_demo --weights $E/trained/weights.bin --merges $DRIVE/tokenizer/merges.txt --clients 1 --requests 1 --max-batch 1
nsys profile --stats=true --trace=cuda,nvtx -o $N/batch16 --force-overwrite true \\
    ./build-gpu/serve_demo --weights $E/trained/weights.bin --merges $DRIVE/tokenizer/merges.txt --clients 16 --requests 1 --max-batch 16
nsys stats --force-export=true -r cuda_gpu_kern_sum -r nvtx_sum $N/batch16.nsys-rep | head -60
ncu --set full --kernel-name regex:gemm --launch-count 3 -o $N/gemm_opt --force-overwrite \\
    ./build-gpu/bench_kernels --only linear --sizes 2048 --impls gpu-opt --runs 1 --warmup 0 || echo "ncu failed: use the manual bandwidth / FLOP/s"
for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool $tool --error-exitcode 1 ./build-gpu/test_kernels | tail -2
done"""),
    ("md", "## H12b · nsys of PyTorch and the timeline figures (after H12)"),
    ("code", """%%bash
cd $REPO
E=$DRIVE/export; N=$DRIVE/nsys
# PyTorch eager (no torch.compile: its compiler threads would fill the timeline), S1 and S3
(cd reference && nsys profile --trace=cuda,nvtx,osrt -o $N/torch_s1_s3 --force-overwrite true \\
    python bench_torch.py --trained $E/trained/model.pt --scale $E/scale_1024x12/model.pt --device cuda \\
    --only S1,S3 --no-compile --runs 3 --warmup 1)
nsys stats --force-export=true -r cuda_gpu_kern_sum $N/torch_s1_s3.nsys-rep | head -30
for f in one_request batch16 torch_s1_s3; do
  nsys export --type sqlite --force-overwrite true -o $N/$f.sqlite $N/$f.nsys-rep > /dev/null
done
python tools/nsys_timeline.py $N/one_request.sqlite report/figures/nsys_one_request.png --title "1 request (serve_demo)"
python tools/nsys_timeline.py $N/batch16.sqlite report/figures/nsys_batch16.png --title "batch 16 (serve_demo)"
python tools/nsys_timeline.py $N/torch_s1_s3.sqlite report/figures/nsys_torch.png --title "PyTorch eager S1 + S3\""""),
    ("md", "## H13 · Demo (3 minutes)"),
    ("code", """!cd $REPO && ./build-gpu/serve_demo --weights $DRIVE/export/trained/weights.bin --merges $DRIVE/tokenizer/merges.txt \\
    --impl gpu-opt --clients 8 --requests 2 --max-batch 8 --max-new 64 --top-p 0.9 --period-ms 200"""),
    ("md", "## H14 · Save results and push"),
    ("code", """!mkdir -p $REPO/results && cp $DRIVE/results/*.csv $REPO/results/ 2>/dev/null; ls $REPO/results
git("-C", REPO, "add", "-A")
git("-C", REPO, "commit", "-m", "<message: what changed>")
git("-C", REPO, "push", "origin", "HEAD")"""),
]


def cell(kind, text):
    lines = [line + "\n" for line in text.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


notebook = {
    "cells": [cell(kind, text) for kind, text in CELLS],
    "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
path = pathlib.Path(__file__).with_name("tinyllm_colab.ipynb")
path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
print(f"{len(CELLS)} cells -> {path}")
