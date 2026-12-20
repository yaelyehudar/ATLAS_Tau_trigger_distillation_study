"""
Net-size sweep: train MLP students of different sizes with and without distillation.

    networks: 12x6 (649 par.), 16x8 (897 par.), 24x12 (1,441 par.)
    alpha:    0 (baseline), 0.5, 0.75, 1   (T = 1, teacher = run_full_data/teacher_mlp)
    seeds:    1, 42, 123
    output:   run_full_data/net_size_sweep/

Runs that already have a metrics.json are skipped, so the script can be stopped and started again.
The 8x4 (417 par.) runs are not retrained: they are in seed_sweep/ and alpha_sweep/.

    python3 run_net_size_sweep.py                      # everything
    python3 run_net_size_sweep.py --hidden 16 8        # one network only
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULL_DATA_DIR = "/Users/user/Desktop/TauTrigger/full_data"
TEACHER_DIR = "run_full_data/teacher_mlp"
OUT_DIR = "run_full_data/net_size_sweep"
NETWORKS = [(12, 6), (16, 8), (24, 12)]
ALPHAS = [0, 0.5, 0.75, 1]
SEEDS = [1, 42, 123]


def run_name(hidden, alpha, seed):
    h = "x".join(map(str, hidden))
    return (f"student_mlp{h}_baseline_s{seed}" if alpha == 0
            else f"student_mlp{h}_from_mlp_a{alpha:g}_T1_s{seed}")


def main(networks=NETWORKS, alphas=ALPHAS, seeds=SEEDS):
    jobs = [(h, a, s) for h in networks for s in seeds for a in alphas]
    todo = [j for j in jobs if not (HERE / OUT_DIR / run_name(*j) / "metrics.json").is_file()]
    print(f"{len(jobs)} runs in the sweep, {len(jobs) - len(todo)} already done, {len(todo)} to train.\n")
    for k, (hidden, alpha, seed) in enumerate(todo, 1):
        name = run_name(hidden, alpha, seed)
        cmd = [sys.executable, "-u", "train_student.py", "--hidden", *map(str, hidden),
               "--alpha", str(alpha), "--init-seed", str(seed), "--data-dir", FULL_DATA_DIR,
               "--out-dir", OUT_DIR, "--name", name]
        if alpha > 0:
            cmd += ["--teacher", "mlp", "--teacher-dir", TEACHER_DIR]
        start = time.time()
        print(f"[{k}/{len(todo)}] {name}", flush=True)
        result = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout[-2000:], result.stderr[-2000:], sep="\n")
            raise SystemExit(f"Training failed: {name}")
        last = [l for l in result.stdout.splitlines() if "efficiency" in l.lower()][-1:]
        print(f"    done in {(time.time() - start) / 60:.1f} min. {' '.join(last)}", flush=True)
    print("\nAll runs of the sweep are done.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hidden", nargs=2, type=int, default=None, help="Train only this network, e.g. 16 8")
    args = p.parse_args()
    main(networks=[tuple(args.hidden)] if args.hidden else NETWORKS)
