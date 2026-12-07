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
import botorch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import numpy as np
import MDAnalysis as mda

from openmm import unit as omm_unit
from openmm.app import PDBFile
from aggrepep.equilibration import run_equilibration
from aggrepep.openmm_helpers import npt_production_run, make_simulation_from_psf
from aggrepep.coagulation_theory import analyze_aggregation_trajectory
from aggrepep.analysis import (
    compute_beta_content_score, 
    compute_aggregation_propensity_contact, 
    compute_aggregation_propensity_sasa,
    compute_aggregation_propensity_sasa_mdt
)
from aggrepep.morphology import analyze_aggregate_shapes

if __name__ == "__main__":
    print("all necessary imports performed")
