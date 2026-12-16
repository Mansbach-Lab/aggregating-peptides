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
from aggrepep.sequence_to_structure import build_structure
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

def strip_terminal_oxt(in_pdb, out_pdb):
    """Remove C-terminal carboxylate oxygens so martinize2 rebuilds the
    terminus from its own modification. Safe to call in place (in==out)."""
    drop = {"OXT", "OT1", "OT2"}
    with open(in_pdb) as fh:
        lines = fh.readlines()          # fully read first
    with open(out_pdb, "w") as out:     # now safe to truncate
        for L in lines:
            if L.startswith(("ATOM", "HETATM")) and L[12:16].strip() in drop:
                continue
            out.write(L)
    return out_pdb

def coarse_grained_pw_pathway(sequence, pep_id, out_dir, params,
                              replica_id=1):

    overwrite = params['overwrite']

    shutil.copytree(params["force_field_path"], out_dir / "martini",
                    dirs_exist_ok=overwrite)
    params["replica_id"] = replica_id
    venvdir = params["venv_dir"]
    ##################################################
    # Step 1: build structure from sequence using sequence_to_structure.py    
    ###################################################
    structure_results = build_structure(
        sequence=sequence,
        sequence_id=pep_id,
        arrangement=params["arrangement"],
        output_dir=str(out_dir),
        build_stacked_sheets=False,
        change_termini=False # done in the martini setup script instead
    )

    strip_terminal_oxt(
        in_pdb=Path(out_dir) / structure_results["pdb"],
        out_pdb=Path(out_dir) / structure_results["pdb"]
    )

    ###################################################
    # Step 2: set up the CG PW simulation
    ###################################################
    logging.info(f"Setting up CG PW simulation for peptide {pep_id} in {out_dir}")
    logging.info(f"{params['neutral_nterminus']=} | {params['neutral_cterminus']=}")
    cg_pw_setup_script = Path("bash_scripts/coarse_grain_pw_setup.sh")
    _monomer_pdb = structure_results["pdb"] #f"{pep_id}.pdb"
    _seq_length = len(sequence)
    _nmol=params.get("nmol", 64)
    _boxL=params.get("box_L",13.3)
    subprocess.run([
        str(cg_pw_setup_script),
        _monomer_pdb,
        str(_seq_length),
        str(out_dir),
        "y" if params["neutral_nterminus"] else "n",
        "y" if params["neutral_cterminus"] else "n",
        str(_nmol),
        str(_boxL),
        str(venvdir)
    ], check=True)

    ###################################################
    # step 3: run a simulation 
    ###################################################
    logging.info(f"Running simulation for {pep_id} (replica {replica_id})")
    
    run_martini_simulation(
        gro=Path(out_dir) / "solvated.gro",
        top=Path(out_dir) / "system.top",
        wdir=out_dir,
        params=params,
        polarizable_water=True,
    )

    ###################################################
    # step 4: run analysis 
    ###################################################
    _universe = mda.Universe(str(Path(out_dir) / "solvated.gro"), str(Path(out_dir) / "prod.xtc"))
    
    aggregation_results = analyze_aggregation_trajectory(_universe, sequence, params=params)
    shape_descriptors   = analyze_aggregate_shapes(      _universe, sequence, params=params)

    _top_fpath, _traj_fpath = str(Path(out_dir) / "solvated.gro"), str(Path(out_dir) / "prod.xtc")
    _frames_per_ns = params['frames_per_ns'] 
    _ap_sasa = compute_aggregation_propensity_sasa(_top_fpath, _traj_fpath, frames_per_ns=_frames_per_ns)

    results = {"shape_descriptors":shape_descriptors, "APsasa":_ap_sasa[0], "SASA_init":_ap_sasa[1], "SASA_avgLast10ns":_ap_sasa[2]}
    for k, v in aggregation_results.items():
        results[k] = v

    return results


def all_atom_pathway(sequence, pep_id, out_dir, params, replica_id=1):
    

    ##################################################
    # Step 1: build structure from sequence using sequence_to_structure.py    
    # ##################################################
    logging.info("Step 1: build structure from sequence")
    
    # returns dict of filenames
    #  'pdb', 'psf', 'assembly_pdb', 'assembly_psf', 'assembly_box'
    structure_results = build_structure(
        sequence=sequence,
        sequence_id=pep_id,
        arrangement=params["arrangement"],
        output_dir=str(out_dir),
        build_stacked_sheets=True,
        change_termini=params["neutralize_termini"]
    )

    ##########################################
    # Step 2: Run equilibation: energy min, nvt and npt equilibrations
    ##########################################
    logging.info("Step 2: Run equilibration")
    randomSeed=42+int(replica_id)
    jobPrefix=structure_results['pdb'].split('.')[0] #f"{pep_id}_parallel"
    jobName=f"{jobPrefix}_rs{randomSeed}"
    wDir=out_dir
    inputFile=structure_results['pdb'] #f"{jobPrefix}.pdb"

    # Termini neutralization requires different simulation building
    # pathway because the termini aren't immediately part of 
    # openmm forcefield objects
    if params["neutralize_termini"]:
        logging.info(f"Neutralized termini requested. Box dimensions read from assembly.box")
        _assembly_prefix = structure_results["assembly_psf"].split(".")[0]

        _box_file = str(Path(wDir) / structure_results['assembly_box'])
        with open(_box_file, "r") as fh:
            lx, ly, lz = (float(v) for v in fh.read().split())
        params["box_dimensions"] = (lx, ly, lz)

        box = np.loadtxt(_box_file)

        remove_intersheet_ions_psf(
            str(Path(wDir)/structure_results["assembly_psf"]), 
            str(Path(wDir)/structure_results["assembly_pdb"]), 
            box,
            str(Path(wDir)/f"{_assembly_prefix}_ionsout.pdb")
        )
        remove_intersheet_waters_psf(
            str(Path(wDir)/structure_results["assembly_psf"]), 
            str(Path(wDir)/f"{_assembly_prefix}_ionsout.pdb"), 
            box,
            str(Path(wDir)/f"{_assembly_prefix}_noWbw.psf"), 
            str(Path(wDir)/f"{_assembly_prefix}_noWbw.pdb")
        )
        
        _psf_file_name = str(Path(wDir) / f"{_assembly_prefix}_noWbw.psf")
        _pdb_file_name = str(Path(wDir) / f"{_assembly_prefix}_noWbw.pdb") 
        simulation = make_simulation_from_psf(
            psf_topfile=_psf_file_name,
            pdb_crdfile=_pdb_file_name,
            params=params
        )
        logging.info(f"Created OpenMM Simulation object for {jobName} with neutralized termini.")

    params["pdb_file"] =  inputFile
    params[ "input_dir"] =  wDir
    params["output_dir"] =  wDir
    params["job_name"] =  jobName
    if not params['job_name'].endswith("_"):
        params['job_name'] += "_"

    params["platform_name"] =  params["platform"]
    params["random_seed"] =  str(randomSeed)
    params["restraint_force_magnitude"] = 10.0

    os.makedirs(params["output_dir"], exist_ok=True)

    pdb_file = inputFile
    prefix = ""
    log_dir = os.path.join(params["output_dir"], "logs/")
    os.makedirs(log_dir, exist_ok=True)

    today = datetime.datetime.now()
    logfilename = f"{pdb_file}-sim.log"
    logging.basicConfig(
        filename= os.path.join(log_dir,logfilename),
        filemode='a',
        format='%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s',
        datefmt="%Y-%m-%d,%H:%M:%S",
        level=logging.INFO
    )
    logging.info(f"==================================== Job {pdb_file} ID  ====================================")
    logging.info("Starting equilibration run...")
    
    pdb = PDBFile(
        os.path.join(params[ "input_dir"], pdb_file)
    )
    if params["neutralize_termini"]:
        simulation = run_equilibration(pdb, params=params, simulation_obj=simulation)
    else:
        simulation = run_equilibration(pdb, params=params)
        
    ##########################################
    # Step 3: Run production
    ##########################################
    logging.info("Step 3: Run production")
    jobName=f"{jobPrefix}_rs{randomSeed}_"

    if params["neutralize_termini"]:
        inputFile="assembly.pdb"
    else:
        inputFile=f"{jobName}solvated_system._pbcFixed.pdb"

    checkpointFile=f"{jobName}nvt_npt_equilibrated_system.xml"

    params["job_name"] = f"{jobPrefix}_rs{randomSeed}_"
    params["output_dir"] = out_dir
    params[ "input_dir"] = out_dir
    params["checkpoint_fname"] = checkpointFile # <--the important one for npt production run function

    ###############
    # load equilibrated system file
    equilibrated_system_pdb = PDBFile( os.path.join(params['input_dir'], inputFile) )

    logging.info(f"Starting npt production run...")
    npt_production_run(equilibrated_system_pdb, params, simulation_obj=simulation)
    logging.info(f"finished npt production run.")

    ##########################################
    # Step 4: Fix PBCs and Run analysis 
    ##########################################
    logging.info("Step 4: Fix PBCs and Run analysis")
    
    trajFile=f"{jobName}npt_production_system_traj.dcd"
    if params["neutralize_termini"]:
        topFile = f"{jobPrefix}.pdb"   # e.g. mj1_parallel.pdb
    else:
        topFile = f"{jobName}solvated_system._pbcFixed.pdb"
    trajFilePBC=f"{jobName}npt_production_system_traj_pbcFixed.dcd"
    
    fix_pdb_periodic_boundaries_and_save(
                      str(Path(wDir) / trajFile), 
                      str(Path(wDir) / trajFilePBC), 
        topology_file=str(Path(wDir) / topFile), 
        protein_only=True          # do remove solvent. 
    )

    if params["save_full_system_traj"]:
        _trajFullFile    = f"{jobName}npt_production_system_full_traj.dcd"
        _topFullFile     = f"{jobName}npt_production_system_full_top.pdb"
        _trajPBCFullFile = f"{jobName}npt_production_system_full_traj_pbcFixed.dcd"
        fix_pdb_periodic_boundaries_and_save(
                        str(Path(wDir) / _trajFullFile), 
                        str(Path(wDir) / _trajPBCFullFile), 
            topology_file=str(Path(wDir) / _topFullFile), 
            protein_only=False          # don't remove solvent. 
        )
        logging.info(f"Fixing PBCs of full system trajectory and saving as")

    _top_fpath  = str(Path(wDir) / structure_results["pdb"])
    _traj_fpath = str(Path(wDir) / trajFilePBC)

    # compute frames per ns for analysis functions
    dt_fs = simulation.integrator.getStepSize().value_in_unit(omm_unit.femtoseconds)
    if abs(dt_fs - float(params["time_step"])) > 1e-6:
        logging.warning(f"Integrator step {dt_fs} fs != params time_step {params['time_step']} fs; using integrator value")
    frames_per_ns = params['frames_per_ns'] 
    logging.info(f"{dt_fs=} fs, output_frequency={params['output_frequency']} steps -> {frames_per_ns=:.3f}")

    beta_content_score  = compute_beta_content_score(             _top_fpath, _traj_fpath, frames_per_ns=frames_per_ns)
    agg_prop_score      = compute_aggregation_propensity_sasa_mdt(_top_fpath, _traj_fpath, frames_per_ns=frames_per_ns)
    agg_prop_contact    = compute_aggregation_propensity_contact( _top_fpath, _traj_fpath, frames_per_ns=frames_per_ns)

    results = {
        "sequence": sequence,
        "pep_id": pep_id,
        "method": "aa",
        "replica_id": replica_id,
        "beta_content_score": beta_content_score,
        "agg_prop_contact": agg_prop_contact,
        "agg_prop_score": agg_prop_score
    }

    return results

def gpu_available(params):
    """
    Decide whether a GPU is available for the simulations. NOTE need to update to use torch or something to properly check available gpus

    We key off the requested accelerator. OpenMM-style GPU platforms are
    CUDA / OpenCL / HIP; CPU / Reference are not GPU platforms. Replace this
    with a real device probe if you want stricter detection.
    """
    accelerator = str(params.get("accelerator", "CPU")).upper()
    return accelerator in {"CUDA", "OPENCL", "HIP"}


def run_replicate(task):
    """
    Run a SINGLE replicate for one sequence, in its own process.

    `task` is a plain tuple of picklable values so that it survives the
    spawn-based process boundary (everything is re-pickled into the child).
    
    Parameters
    ----------
    task : tuple
        (sequence, pep_id, replica_id, base_odir, params, use_aa)

    notes:
      * One *process* per replicate (not a thread): each simulation gets an
        isolated Python/OpenMM state. Combined with the "spawn" start method
        (see main)
      * All `n_jobs` replicates target the same GPU. They share it via the
        driver's time-slicing (or CUDA MPS if configured). You are responsible
        for making sure `n_jobs` concurrent simulations actually fit in GPU
        memory -- nothing here enforces/checks that.
      * The parent's logging config does NOT propagate to spawned children, so
        each replicate (re)configures logging to its own file inside its output
        dir. Because each child is a separate process, there is no cross-process
        log-file contention.
    """
    seq, pep_id, replica_id, base_odir, params, use_aa = task
    base_odir = Path(base_odir)


    if use_aa:
        pathway_tag = "aa"
        _params = dict(params["all_atom_simulation"])
    else:
        pathway_tag = "cg"
        _params = dict(params["coarse_grained_martini"])


    _odir = base_odir / pathway_tag / f"replica-{replica_id}"
    os.makedirs(_odir, exist_ok=True)

    save_resolved_params(_params, _odir / "resolved_params.json")
    # Per-process logging -> this replicate's own file. force=True so it also
    # works if a worker process is reused for another task later.
    logging.basicConfig(
        filename=str(_odir / "replica.log"),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        force=True,
    )
    logging.info(f"Starting {pathway_tag} replicate {replica_id} for {pep_id} | seq={seq}")
    
    logging.info(f"Saving params used by this replicate at {_odir / 'resolved_params.json'}")
    logging.info(f"Resolved parameters for this replicate: {_params}")
    save_resolved_params(_params, _odir / "resolved_params.json")
    results_fname = f"{pathway_tag}_analysis_results.pkl"

    try:
        if use_aa:
            logging.info(f"Running all-atom pathway for peptide {pep_id} (replica {replica_id})")
            results = all_atom_pathway(seq, pep_id, _odir, _params, replica_id=replica_id)
        else:
            logging.info(f"Running coarse-grained pathway for peptide {pep_id} (replica {replica_id})")
            results = coarse_grained_pw_pathway(seq, pep_id, _odir, _params, replica_id=replica_id)

        with open(_odir / results_fname, "wb") as f:
            pkl.dump(results, f)

        logging.info(f"Finished {pathway_tag} replicate {replica_id} for {pep_id}")

        # Return only a lightweight summary; the heavy `results` object stays on
        # disk (avoids shipping large arrays back across the process boundary).
        return {
                "pep_id": pep_id,
              "sequence": seq,
            "replica_id": replica_id,
               "pathway": pathway_tag,
            "output_dir": str(_odir),
                "status": "ok",
        }
    except Exception as e:
        logging.exception(f"Replicate {replica_id} for {pep_id} FAILED: {e}")
        return {
                "pep_id": pep_id,
              "sequence": seq,
            "replica_id": replica_id,
               "pathway": pathway_tag,
            "output_dir": str(_odir),
                "status": "failed",
                 "error": repr(e),
        }
