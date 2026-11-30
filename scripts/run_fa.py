"""Run PFS fiber assignment (netflow) on the inputs prepared by scripts/make_fa_input.py.

Run it with the fiber-assignment environment, not with venv/:

    netflow-env/bin/python scripts/run_fa.py [NAME] [--seed 0] [--resume]

It works in output/fa/<NAME>/ and drives the unmodified code of pfs_co_fa_mock/core:
preproc_data.preproc_cos_targets, then netflow_run.main, which assigns the pointings one after
the other in the order of data_raw/ppcList.ecsv; a target observed once is not observed again.
Results: nf_output/v<seed>/<ppc_code>_nf_output.txt, one line per assigned fibre.
scripts/merge_fa.py turns them into one table.

A run over several hundred pointings takes a few hours. To keep it running after logout:

    setsid nohup netflow-env/bin/python scripts/run_fa.py > logs/run_fa.log 2>&1 < /dev/null &

and, if it was interrupted, continue with --resume.
"""
import argparse
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]

# netflow builds its optimisation model by iterating over sets of strings, whose order follows
# Python's string hashing, which is randomised per process. Different orders make Gurobi return
# different, equally good solutions. Fix the hash seed (it must be set before Python starts) so
# that a run can be reproduced and --resume gives the result of an uninterrupted run.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("name", nargs="?", default="fs2_fdfc", help="run name, i.e. subdirectory of output/fa/ (default: %(default)s)")
parser.add_argument("--seed", type=int, default=0,
                    help="random seed of netflow (tie breaking and Gurobi); results go to nf_output/v<seed>/ (default: %(default)s)")
parser.add_argument("--npointings", type=int, default=None, help="only run this many pointings (default: all)")
parser.add_argument("--resume", action="store_true",
                    help="skip the pointings that already have an output file and continue after them")
parser.add_argument("--threads", type=int, default=None, help="Gurobi threads (default: as in config.yaml)")
parser.add_argument("--core", type=Path, default=REPO_DIR / "pfs_co_fa_mock/core",
                    help="directory with the netflow driver code (default: %(default)s)")
args = parser.parse_args()

run_dir = REPO_DIR / "output/fa" / args.name
if not (run_dir / "config.yaml").is_file():
    sys.exit("{} not found; run scripts/make_fa_input.py first.".format(run_dir / "config.yaml"))

# The core modules import each other by bare name and use paths relative to the working directory.
sys.path.insert(0, str(args.core))
os.chdir(run_dir)
Path("log").mkdir(exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np                              # noqa: E402
import yaml                                     # noqa: E402
from astropy.table import Table                 # noqa: E402
from utils.io import load_config, init_log      # noqa: E402
import preproc_data                             # noqa: E402
import netflow_run                              # noqa: E402

label = "{}_v{}".format(args.name, args.seed)

# ---------------------------------------------------------------- configuration of this run
with open("config.yaml") as f:
    config = yaml.safe_load(f)
config["random_seed"] = args.seed
config["gurobiOptions"]["seed"] = args.seed
config["npointings"] = args.npointings
if args.threads is not None:
    config["gurobiOptions"]["threads"] = args.threads

ppc_codes = list(Table.read(config["pointings_config"]["ppc_file"], format="ascii.ecsv")["ppc_code"])
nf_dir = Path(config["nf_output_dir"]) / "v{}".format(args.seed)
done = [(nf_dir / "{}_nf_output.txt".format(code)).is_file() for code in ppc_codes]
if args.resume:
    # the last file may be incomplete if the run was killed while writing it: redo that pointing
    config["npstart"] = max(int(np.argmin(done)) if not all(done) else len(done), 1) - 1
    if all(done):
        sys.exit("All {} pointings are done already.".format(len(done)))
    print("Resuming at pointing {} of {}".format(config["npstart"] + 1, len(ppc_codes)))
elif any(done):
    sys.exit("{} already holds results of {} pointings; use --resume to continue, another --seed, "
             "or remove that directory to start again.".format(nf_dir, sum(done)))

config_file = "log/config_{}.yaml".format(label)
with open(config_file, "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)


# ---------------------------------------------------------------- adaptations to a mock without ancillary targets
# core/ mirrors the observation code and is not edited; the two functions below are replaced
# from here instead.
_def_classdict = netflow_run.def_classdict


def def_classdict_without_ancillary(config):
    """Cost classes of the observation code, minus the ancillary targets the mock does not have.

    def_classdict reads the priorities of the ancillary targets from a file. Give it a file with
    one dummy priority so that the costs of the other classes stay those of the observation code.
    """
    dummy = "log/dummy_anc_{}.fits".format(label)
    Table({"Priority": np.array([1], dtype=np.int32)}).write(dummy, format="fits", overwrite=True)
    classdict = _def_classdict({**config, "nf_input_files": {**config["nf_input_files"], "anc_file": dummy}})
    os.remove(dummy)
    return {key: value for key, value in classdict.items() if not key.startswith("anc")}


_check_fiber_allocation = netflow_run.check_fiber_allocation


def check_fiber_allocation_or_warn(*args, **kwargs):
    """The diagnostic fails if a pointing has no sky or no flux-standard fibre; do not stop the run for it."""
    try:
        return _check_fiber_allocation(*args, **kwargs)
    except Exception as error:
        netflow_run.logger.warning("check_fiber_allocation failed ({!r}); continuing.".format(error))
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)


netflow_run.def_classdict = def_classdict_without_ancillary
netflow_run.check_fiber_allocation = check_fiber_allocation_or_warn

# ---------------------------------------------------------------- run
cos_file = Path(config["nf_input_files"]["cos_file"])
raw_file = Path(config["ssp_co_targets_file"])
if not cos_file.is_file() or cos_file.stat().st_mtime < raw_file.stat().st_mtime:
    init_log("./log/run_{}.log".format(label))
    preproc_data.preproc_cos_targets(load_config(config_file), plot_targets=True)

sys.argv = ["run_fa.py", "-c", config_file, "-r", label]
netflow_run.main()
print("Done: {}".format(run_dir / nf_dir))
