"""Run the complete frozen-encoder analysis. Run from this directory: python run_all.py"""
import subprocess, sys
from config import ENCODERS, SPLIT

py = sys.executable
run = lambda *a: subprocess.run([py, *a], check=True)
if not SPLIT.exists():
    run("make_split.py")
run("svm_baseline.py")
for k in ENCODERS:
    run("embed.py", k)
    run("encoder_eval.py", k)
run("error_analysis.py")
run("pii_scan.py")
run("build_tables.py")
run("build_figures.py")
