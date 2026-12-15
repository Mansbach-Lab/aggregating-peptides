"""
Simulation driver script.

Adapted from the Bayesian-Optimization main_driver, but all Bayesian-optimization logic
has been removed. This version simply runs molecular simulations for a set of
input sequences. For every sequence it launches `params["n_jobs"]` replicates,
which run *concurrently* (sharing a single GPU when one is available).
"""

import os
import datetime
import shutil
import subprocess
import sys
import json
import logging
import argparse
import pickle as pkl
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import numpy as np
import MDAnalysis as mda

from openmm import unit as omm_unit
from openmm.app import PDBFile
from aggrepep.params import load_params, load_config, save_resolved_params
from aggrepep.equilibration import run_equilibration
from aggrepep.solvent_tools import remove_intersheet_ions_psf, remove_intersheet_waters_psf
from aggrepep.openmm_helpers import npt_production_run, make_simulation_from_psf
from aggrepep.martini_simulation import run_martini_simulation

from aggrepep.coagulation_theory import analyze_aggregation_trajectory
from aggrepep.analysis import (
    compute_beta_content_score, 
    compute_aggregation_propensity_contact, 
    compute_aggregation_propensity_sasa,
    compute_aggregation_propensity_sasa_mdt
)
from aggrepep.morphology import analyze_aggregate_shapes
from aggrepep.openmm_helpers import fix_pdb_periodic_boundaries_and_save
from aggrepep.run_simulations import coarse_grained_pw_pathway, all_atom_pathway, _gpu_available, _run_replicate


def main(inputs, params):
    """
    Simulation driver.

    Parameters
    ----------
    inputs : dict
        Mapping {pep_id: sequence}. One simulation "experiment" per entry.
        NOTE: since the *pep_id* is the key, keep the input IDs unique.
    params : dict
        Run parameters. Must contain "n_jobs": the number of replicates to run
        per sequence, which is ALSO the number of replicates run concurrently.
    """

    SMOKE_TEST = params["SMOKE_TEST"]
    # Pathway selection used to be driven by BO fidelity. Without BO we default
    # to the coarse-grained pathway unless the
    # caller explicitly opts into the all-atom pathway.
    USE_AA = params["USE_AA"]

    n_jobs = int(params["n_jobs"])
    if n_jobs < 1:
        raise ValueError(f"params['n_jobs'] must be >= 1, got {n_jobs}")

    gpu = _gpu_available(params)
    logging.info(
        f"Driver start | n_sequences={len(inputs)} | replicates/seq=n_jobs={n_jobs} "
        f"| accelerator={params['accelerator']} | gpu_available={gpu} | USE_AA={USE_AA} "
        f"| SMOKE_TEST={SMOKE_TEST}"
    )
    if gpu:
        logging.info(
            f"All {n_jobs} replicates per sequence will share the SAME GPU "
            f"(time-sliced, or via CUDA MPS if configured). Ensure they fit in GPU memory."
        )

    # 'spawn' start method: makes fresh interpreters 
    # as a safe way to run several GPU simulations
    # concurrently from a single parent process.
    mp_ctx = multiprocessing.get_context("spawn")

    _Ac_present=False
    for _id in inputs.keys():
        if "-Ac-" in _id:
            _Ac_present=True
            break

    driver_results = {}  # pep_id -> list of per-replicate summaries
    for pep_id, seq in inputs.items():
        logging.info(f"Processing peptide {pep_id} | seq={seq} | launching {n_jobs} replicate(s)")

        base_odir = Path(params['wdir']) / f"{pep_id}"
        base_odir.mkdir(parents=True, exist_ok=True)
        # Pre-create the pathway dir in the parent to avoid mkdir races between
        # the concurrent workers (each replica subdir is unique per worker).
        (base_odir / ("aa" if USE_AA else "cg")).mkdir(parents=True, exist_ok=True)
        
        if _Ac_present:
            if "-Ac-" in pep_id:
                params["neutral_nterminus"]=True
                logging.info(f"using neutral N-terminus: {params['neutral_nterminus']} | using neutral C-terminus: {params['neutral_cterminus']}")
            else:
                params["neutral_nterminus"]=False
                logging.info(f"using neutral N-terminus: {params['neutral_nterminus']} | using neutral C-terminus: {params['neutral_cterminus']}")

        # One task per replicate. replica_id is 1-indexed to match the original.
        tasks = [
            (seq, pep_id, replica_id, str(base_odir), params, USE_AA)
            for replica_id in range(1, n_jobs + 1)
        ]

        rep_summaries = []
        # max_workers == n_jobs: all replicates for this sequence run at once.
        # A fresh executor per pep_id keeps GPU concurrency capped at n_jobs and
        # avoids mixing replicates from different pep_ids on the device.
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp_ctx) as executor:
            future_to_rep = {executor.submit(_run_replicate, t): t[2] for t in tasks}
            for fut in as_completed(future_to_rep):
                replica_id = future_to_rep[fut]
                try:
                    summary = fut.result()
                except Exception as e:
                    # _run_replicate catches its own errors, but guard against a
                    # hard worker crash so one bad replicate can't kill the batch.
                    logging.exception(f"{pep_id} replicate {replica_id} crashed: {e}")
                    summary = {
                        "pep_id": pep_id, "sequence": seq, "replica_id": replica_id,
                        "pathway": "aa" if USE_AA else "cg",
                        "status": "crashed", "error": repr(e),
                    }
                rep_summaries.append(summary)
                logging.info(f"{pep_id} | replicate {summary['replica_id']} -> {summary['status']}")

        rep_summaries.sort(key=lambda s: s["replica_id"])
        driver_results[pep_id] = rep_summaries

    # Persist a small run-level summary of where everything landed.
    os.makedirs("outputs", exist_ok=True)
    jobname = params.get("jobname", "sim_driver")
    output_fpath = f"{params['wdir']}/{jobname}_batch_driver_results.pkl"
    logging.info(f"writing driver summary to {output_fpath}")
    with open(output_fpath, "wb") as fobj:
        pkl.dump(driver_results, fobj)

    return driver_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True, help="Path to input CSV file containing peptide IDs and sequences")
    parser.add_argument("--wdir", required=True, help="Working directory path")
    parser.add_argument("--params_file", required=False, default=None, help="Path to JSON file containing parameters. Example params.json file in main folder.")
    parser.add_argument("--smoke_test", action="store_true", help="Whether to run in smoke test mode (overrides parameters to use smaller numbers for quick testing)")
    parser.add_argument("--n_jobs", type=int, default=None, help="Replicates per sequence, run concurrently (shared GPU when available).")

    params = parser.parse_args()
    params = vars(params)

    # Capture an explicit CLI --n_jobs before the params file can overwrite it.
    cli_n_jobs = params["n_jobs"]

    args = vars(parser.parse_args())          # make --params_file required=True now
    use_aa  = load_params(args["params_file"], "run")["USE_AA"]
    section = "all_atom_simulation" if use_aa else "coarse_grained_martini"
    overrides = {section: {"total_npt_time": 2.0}} if args["smoke_test"] else {}

    cfg = load_config(args["params_file"], sections=(section,), overrides=overrides)

    params = {**args, **cfg}
    params["SMOKE_TEST"]  = args["smoke_test"]
    params["n_jobs"]      = args["n_jobs"] or cfg["n_jobs"] or 1     # CLI > file > 1
    params["accelerator"] = cfg[section]["platform"]
    if not use_aa:
        params["neutral_nterminus"] = cfg[section]["neutral_nterminus"]
        params["neutral_cterminus"] = cfg[section]["neutral_cterminus"]
        
    os.makedirs("logs/", exist_ok=True)
    n_log_files = len(os.listdir("logs/"))

    log_prefix = f"{n_log_files:04}"
    if params["SMOKE_TEST"]:
        log_prefix = f"smoke_test_{log_prefix}"
    else:
        log_prefix = f"sim_driver_run_{log_prefix}"

    log_fname = f"{log_prefix}.log"
    logging.basicConfig(
        filename=os.path.join("logs/", log_fname),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    ###############################################################
    # build inputs = {pep_id: sequence} 
    df = pd.read_csv(params["input_file"])
    inputs = {pid: seq for seq, pid in zip(df["sequence"], df["pep-id"])}
    logging.info(f"Input are {inputs}")
    ###############################################################

    logging.info(f"=================== Starting simulation driver {params['SMOKE_TEST']=} | n_jobs={params['n_jobs']} ===================")
    logging.info(f"")

    main(inputs, params)
