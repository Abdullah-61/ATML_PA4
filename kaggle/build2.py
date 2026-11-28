"""Builds Kaggle script kernels for Task 2.  usage: python build2.py smoke|full|b3"""
import base64, glob, json, os, sys
mode = sys.argv[1]
src = {os.path.basename(p): base64.b64encode(open(p, "rb").read()).decode()
       for ext in ("py", "md", "json") for p in glob.glob(f"../task2/*.{ext}")}
args = {"smoke": "--smoke --stages A,B,C,codec", "full": "--stages A,B,C,codec", "b3": "--stages b3", "smokeC": "--smoke --stages C,codec", "fullB": "--stages B", "fullAC": "--stages A,C,codec", "smokeB3": "--smoke --stages b3", "b3": "--stages b3"}[mode]
run = f'''import base64, os, subprocess, sys, time
FILES = {src!r}
os.makedirs("/kaggle/code", exist_ok=True)
for n, b in FILES.items():
    open("/kaggle/code/" + n, "wb").write(base64.b64decode(b))
subprocess.run("pip install -q transformers==4.57.1 huggingface_hub==0.36.2 accelerate", shell=True)
subprocess.run("nvidia-smi; free -g; nproc; df -h /kaggle/working", shell=True)
r = "/kaggle/repo/atml-pa4-datasets"
if not os.path.isdir(r):
    subprocess.run("mkdir -p /kaggle/repo && git clone --depth 1 https://github.com/AbDu11aHHH/atml-pa4-datasets " + r, shell=True, check=True)
subprocess.run([sys.executable, "scripts/validate_assets.py"], cwd=r)
subprocess.run([sys.executable, "scripts/mqar_generator.py"], cwd=r)
log = open("/kaggle/working/run_log.txt", "a")
t = time.time()
rc = 0
smoke = "--smoke" if "--smoke" in "{args}" else ""
stage_list = "{args}".split("--stages")[1].strip().split(",")
groups = [[s] for s in stage_list] if len(stage_list) > 1 else [stage_list]
for g in groups:   # every stage in its own process: GPU memory is fully released between stages
    cmd = [sys.executable, "-u", "run_task2.py", "--data-dir", r, "--out", "/kaggle/working/results2", "--b3-dir", "/kaggle/code", "--stages", ",".join(g)] + ([smoke] if smoke else [])
    rc |= subprocess.run(cmd, cwd="/kaggle/code", stdout=log, stderr=subprocess.STDOUT).returncode
    log.flush()
log.close()
print("run rc", rc, "elapsed", time.time() - t)
print(open("/kaggle/working/run_log.txt").read()[-8000:])
'''
d = f"task2_{mode}"; os.makedirs(d, exist_ok=True)
open(f"{d}/run.py", "w").write(run)
json.dump({"id": f"YOUR_KAGGLE_USERNAME/pa4-task2-{mode}", "title": f"pa4-task2-{mode}", "code_file": "run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
           "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=2)
print("built", d)
