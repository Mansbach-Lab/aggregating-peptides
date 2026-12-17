import json
import shutil
import subprocess
import sys
from pathlib import Path

import os
import pickle as pkl
import argparse
import logging

import torch
import pandas as pd
import numpy as np
import MDAnalysis as mda

from openmm.app import PDBFile
from aggrepep.params import load_config, validate_params
from aggrepep.openmm_helpers import npt_production_run

from aggrepep.simulations import (
    all_atom_pathway, 
    coarse_grained_pw_pathway, 
    run_replicate, 
    gpu_available
)

from aggrepep.bayesian_optimization import MultiFidelityBO_Wu2019KG
from aggrepep.generative_model import GenerativeModelWrapper

from aggrepep.coagulation_theory import analyze_aggregation_trajectory
from aggrepep.morphology import analyze_aggregate_shapes

from aggrepep.analysis import (
    compute_beta_content_score, 
    compute_aggregation_propensity_contact, 
    compute_aggregation_propensity_sasa,
    compute_aggregation_propensity_sasa_mdt
)

def encode_initial_data(df, model):
    _sequences = df.sequence.to_list()
    _fidelities= df.fidelity.to_numpy().reshape(-1,1)
    _scores    = df.score.to_numpy().reshape(-1,1)

    _initial_train_set, _mu = model.encode_sequences_to_latent(_sequences, return_latent_points=True)      # (n_sequences, n_reduced_dim)
    logging.info(f"{_fidelities.shape=}, {_initial_train_set.shape=}, {len(_sequences)=}, {_mu.shape=}")
    train_x =  np.concatenate([_initial_train_set, _fidelities], axis=1)   # (n_sequences, n_reduced_dim+1)
    train_y = _scores

    return train_x, train_y

def main(params):
    
    pep_ids = ["driver-test-mj10"]
    sequences = ["KGSGSNITINITI"]

    SMOKE_TEST             = params["SMOKE_TEST"]
    USE_AA = False
    N_ITERATIONS = params["bayesian_optimization"]["iterations"]
    
    ################################################
    # load generative model
    ################################################
    generative_model = GenerativeModelWrapper(params["generative_model"], params["bayesian_optimization"])

    # encode initial dataset
    df = pd.read_csv(params["bayesian_optimization"]["initial_dataset_fpath"])
    train_x, train_y = encode_initial_data(df, generative_model)
    train_x, train_obj = torch.from_numpy(train_x), torch.from_numpy(train_y)


    ################################################
    # --- initialize BO object with some initial data (can be empty) ---
    # the BO object owns the dataset and the surrogate model, 
    # and implements the BayesOpt logic
    # (except scoring the candidates, which is done below)
    ################################################
    # train_x = torch.rand((2,6))  # 2 initial candidates, 5 design dimensions + 1 fidelity dimension
    # train_x[0, -1] = 0.0  # low-fidelity candidate
    # train_x[1, -1] = 1.0  # high-fidelity candidate
    # train_obj = torch.tensor(
    #     [
    #         [25.82],  # low-fidelity score for candidate 1; mj10, SzalaMendyk2023 kf score
    #         [0.9878 + 1.1592]   # high-fidelity score for candidate 2 ; mj11 0.9878 + 1.1592 (APcontact + APsasa)
    #     ]
    # )
    logging.info(f"Initializing Bayesian Optimization with train_x: {train_x.shape} and train_obj: {train_obj.shape}")
    
    #################################
    # Make BayesOpt object.
    # Owns the dataset and the surrogate model
    # implements bayesian optimization logic except scoring
    # scoring of candidates done outside the object.
    _bo = dict(params["bayesian_optimization"])
    _bo["SMOKE_TEST"] = SMOKE_TEST
    BayesOpt = MultiFidelityBO_Wu2019KG(
        train_x, train_obj, params=_bo
    )
    
    pep_id_prefix = "bo-peptide-"
    if SMOKE_TEST:
        pep_id_prefix = "smoke-test-peptide-"

    ################################################
    # Main Bayesian Optimization loop 
    ################################################
    cumulative_cost = 0.0
    bayesopt_results={
        "sequences":[],
        "fidelity" :[],
        "score"    :[],
        "cumulative_cost":[],
    }

    for i in range(N_ITERATIONS):
        new_latent_point, cost = BayesOpt.suggest()
        new_scores = torch.empty((new_latent_point.shape[0], 1), dtype=torch.double)  # placeholder for scores of the new candidates
        logging.info(f"{new_latent_point.shape} candidate(s) suggested by BO with cost {cost:.2f}")

        cumulative_cost += cost

        pep_id = f"{pep_id_prefix}{i}"
        # pep_id = pep_ids[i]
        # seq    = sequences[i]

        if new_latent_point[0,BayesOpt.fidelity_col].item() >= params["bayesian_optimization"]["high_fidelity_threshold"]:
            USE_AA=True
            logging.info(f"BO iteration {i+1}/{N_ITERATIONS} | Suggested high-fidelity evaluation")
        else:
            USE_AA=False
            logging.info(f"BO iteration {i+1}/{N_ITERATIONS} | Suggested low-fidelity evaluation")

        ################################################
        # Generate sequence from suggested latent point
        ################################################
        _seq_latent_point = new_latent_point[:,:BayesOpt.fidelity_col]
        _fidelity         = new_latent_point[:, BayesOpt.fidelity_col]

        seq = generative_model.decode_latent_point(_seq_latent_point.float())
        if len(seq) == 1:
            seq = seq[0]
        
        if SMOKE_TEST:
            USE_AA=False
            seq = "KGNITINITI"
            print(f"forcing {USE_AA=} and hard-coded sequence={seq} for smoke test")
            logging.info(f"forcing {USE_AA=} and hard-coded sequence={seq} for smoke test")

        logging.info(f"BO iteration {i+1}/{N_ITERATIONS} | decoded sequence = {seq}.")

        # logging.info(f"Processing peptide {pep_id} with sequence {seq}")
        logging.info(f"iteration {i+1}/{N_ITERATIONS} | Processing peptide {pep_id} with sequence {seq}")
        _odir = Path(params['wdir']) / f"{pep_id}"
        if not _odir.exists():
            _odir.mkdir(parents=True)

        ################################################
        # run either the CG PW pathway or the AA pathway
        ################################################
        _apsasa, _apcontact = None, None
        _fibrallity_sigmoided, _kf_sigmoided = None, None
        if USE_AA:
            logging.info(f"Running all-atom pathway for peptide {pep_id}")
            _params = dict(params["all_atom_simulation"])

            _replica_id = 1
            _odir = _odir / "aa" / f"replica-{_replica_id}"
            os.makedirs(_odir, exist_ok=True)

            all_atom_results = all_atom_pathway(   seq, pep_id, _odir, _params, replica_id=_replica_id)
            
            _apsasa    = all_atom_results["agg_prop_score"  ][0]
            _apcontact = all_atom_results["agg_prop_contact"][0]
            new_scores = torch.tensor([[_apsasa + _apcontact]], dtype=torch.double)

            with open(_odir / "aa_analysis_results.pkl", "wb") as f:
                pkl.dump(all_atom_results, f)
        else:
            logging.info(f"Running coarse-grained pathway for peptide {pep_id}")
            _params = dict(params["coarse_grained_martini"])
            
            _params["params_file"] = params["params_file"]
            _params["neutral_nterminus"] = params["neutral_nterminus"]
            _params["neutral_cterminus"] = params["neutral_cterminus"]

            _replica_id = 1
            _odir = _odir / "cg" / f"replica-{_replica_id}"
            os.makedirs(_odir, exist_ok=True)

            cg_results = coarse_grained_pw_pathway(seq, pep_id, _odir, _params, replica_id=_replica_id)

            ###
            # normalize scores so all scores are on the same scale (0-1ish)
            _kf = torch.tensor([[cg_results["SzalaMendyk2023"]["kf"]]], dtype=torch.double)

            _shape_descriptors = cg_results["shape_descriptors"]["ffi"]
            _fibrallity = torch.tensor(
                _shape_descriptors["l1_div_l2"]*_shape_descriptors["fiber_count"], 
                dtype=torch.double
            )
            _fibrallity = _fibrallity[-100:].mean()  # average over the last 100 frames

            ##
            # Kinetics factor
            # sigmoid to map to (0,1) range. 
            # Chosen Paremeters map kf=10 to 0.17, kf=30 to 0.5, kf=100 to 0.99. 
            # Anything above 60 begins to have diminishing returns
            _kf_sigmoided = 1.0 / (1.0 + torch.exp( -8.0*((_kf/100.0) - 0.3 ) )) 

            # Fibrality factor
            # Chosen parameters map 0 to 0.029, 9 to 0.52, 25 to 0.99, 
            _fibrality_sigmoided = 1.0 / (1.0 + torch.exp( -10.0*((_fibrallity/25.0) - 0.35 ) )) 

            new_scores = _kf_sigmoided + _fibrality_sigmoided

            with open(_odir / "cg_analysis_results.pkl", "wb") as f:
                pkl.dump(cg_results, f)
        
        ################################################
        # register new observation (candidate + score) and refit surrogate model
        ################################################
        logging.info("Registering new observation to BO and refitting model...")
        # NOTE: the last column of new_latent_point is the fidelity level (0 for low-fidelity, 1 for high-fidelity)
        BayesOpt.register_observations(new_latent_point, new_scores)

        bayesopt_results["sequences"].append( seq )
        bayesopt_results["fidelity" ].append( _fidelity )
        bayesopt_results["score"    ].append( new_scores.item() )
        bayesopt_results["cumulative_cost"].append( cumulative_cost )
        logging.info(f"BO iteration {i+1}/{N_ITERATIONS} | {seq=}, {_fidelity=},score={ new_scores.item() }, {cumulative_cost=}")
        logging.info(f"BO iteration {i+1}/{N_ITERATIONS} | scores: {_kf_sigmoided=}, {_fibrality_sigmoided=}, {_apsasa=}, {_apcontact=}")
    
    bo_jobname = params["bayesian_optimization"]["jobname"]
    output_fpath = f"{params['wdir']}/{bo_jobname}_bo_results.pkl"
    logging.info(f"writing BayesOpt results to {output_fpath}")
    with open(output_fpath, "wb") as fobj:
        pkl.dump(bayesopt_results, fobj)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wdir", required=True, help="Working directory path")
    parser.add_argument("--params_file", required=False, default=None, help="Path to JSON file containing parameters. Optional as parameters have defaults.")
    parser.add_argument("--smoke_test", action="store_true", help="Whether to run in smoke test mode (overrides parameters to use smaller numbers for quick testing)")
    
    params = parser.parse_args()
    params = vars(params)

    smoke_test = params["smoke_test"]
    ##
    sections = ("all_atom_simulation", "coarse_grained_martini", "generative_model", "bayesian_optimization")
    if params["smoke_test"]:
        overrides = (
            {"all_atom_simulation": {"total_npt_time": 2.0},
             "coarse_grained_martini": {"total_npt_time": 2.0}}
        )
    else:
        overrides = {}

    cfg = load_config(params["params_file"], sections=sections, overrides=overrides)

    params = {**params, **cfg}
    params["SMOKE_TEST"] = params["smoke_test"]
    params["neutral_nterminus"] = cfg["coarse_grained_martini"]["neutral_nterminus"]
    params["neutral_cterminus"] = cfg["coarse_grained_martini"]["neutral_cterminus"]

    os.makedirs("logs/", exist_ok=True)
    n_log_files = len(os.listdir("logs/"))

    log_prefix  = f"{n_log_files:04}"
    if params["smoke_test"]:
        log_prefix = f"smoke_test_{log_prefix}"
    else:
        log_prefix = f"bayesopt_run_{log_prefix}"

    log_fname = f"{log_prefix}.log"
    logging.basicConfig(
        filename=os.path.join("logs/", log_fname),
        level=logging.INFO, 
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logging.info(f"=================== Starting main loop {params['smoke_test']=}===================")
    logging.info(f"")

    main(params)
