"""Builds Kaggle script kernels (source embedded as base64, like PA3).  usage: python build.py smoke|full"""
import base64, glob, json, os, sys
mode = sys.argv[1]
src = {os.path.basename(p): base64.b64encode(open(p, "rb").read()).decode() for p in glob.glob("../task1/*.py")}
args = {"smoke": "--tiny --out /kaggle/working/results", "full": "--fallback-public --out /kaggle/working/results",
        "official": "--data-dir /kaggle/working/atml-pa4-datasets --out /kaggle/working/results"}[mode]
run = f'''import base64, os, subprocess, sys, shutil, time
FILES = {src!r}
os.makedirs("/kaggle/code", exist_ok=True)
for n, b in FILES.items():
    open("/kaggle/code/" + n, "wb").write(base64.b64decode(b))
subprocess.run("pip install -q transformers==4.57.1 huggingface_hub==0.36.2 datasets==3.6.0 accelerate tabulate scipy", shell=True)
subprocess.run("nvidia-smi; free -g; df -h /kaggle/working", shell=True)
os.makedirs("/kaggle/working/results", exist_ok=True)
if "{mode}" == "official":
    r = "/kaggle/working/atml-pa4-datasets"
    if not os.path.isdir(r + "/data/public_locked"):
        if not os.path.isdir(r):
            subprocess.run("git clone --depth 1 https://github.com/AbDu11aHHH/atml-pa4-datasets " + r, shell=True, check=True)
        subprocess.run([sys.executable, "-u", "scripts/setup_data.py", "--public"], cwd=r, check=True)
        subprocess.run([sys.executable, "scripts/check_setup.py"], cwd=r)
    for f in ("data/local_source_revisions.json",):
        shutil.copy(r + "/" + f, "/kaggle/working/results_source_revisions.json")
log = open("/kaggle/working/run_log.txt", "a")
t = time.time()
rc = subprocess.run([sys.executable, "-u", "run_task1.py"] + "{args}".split(), cwd="/kaggle/code", stdout=log, stderr=subprocess.STDOUT).returncode
log.flush()
rc2 = subprocess.run([sys.executable, "-u", "make_report.py", "--out", "/kaggle/working/results"], cwd="/kaggle/code", stdout=log, stderr=subprocess.STDOUT).returncode
log.close()
print("run rc", rc, "report rc", rc2, "elapsed", time.time() - t)
print(open("/kaggle/working/run_log.txt").read()[-6000:])
'''
d = f"{mode}"; os.makedirs(d, exist_ok=True)
open(f"{d}/run.py", "w").write(run)
json.dump({"id": f"YOUR_KAGGLE_USERNAME/pa4-task1-{mode}", "title": f"pa4-task1-{mode}", "code_file": "run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
           "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=2)
