"""
martini_simulation.py 
Holds a function for running the Martini (CG) OpenMM simulation.

This is the body of scripts/test_run_martini_openmm.py as an importable
function, so that we can call it directly instead of starting a
subprocess.

Expects `params` to be the "coarse_grained_martini" section returned by
aggrepep.params.load_params(...) (or load_config(...)[...]), plus
"replica_id" if you want a different seed per replica.
"""

import logging
import math
import os

import martini_openmm as martini
from mdtraj.reporters import XTCReporter
from openmm import LangevinIntegrator, MonteCarloBarostat, Platform
from openmm.app import GromacsGroFile, Simulation, StateDataReporter
from openmm.unit import bar, femtosecond, kelvin, kilojoule_per_mole, nanometer, picosecond

logger = logging.getLogger(__name__)

__all__ = ["run_martini_simulation"]


def run_martini_simulation(gro, top, wdir, params, polarizable_water=True, checkpoint_every_ns=100.0):
    """
    Minimize, equilibrate (NVT then NPT) and run NPT production for a Martini system.

    Parameters
    ----------
    gro, top : str or Path
        Solvated coordinates (.gro) and topology (.top) from the CG setup step.
    wdir : str or Path
        Output directory: state.csv, prod.xtc, prod_*ns.state / .chk.
    params : dict
        CG section from aggrepep.params (platform, temperature, pressure, time_step,
        friction, output_frequency, random_seed, n_nvt_steps, n_npt_steps,
        n_production_steps, total_npt_time) plus optional "replica_id".
    polarizable_water : bool
        True -> epsilon_r 2.5 (Martini PW); False -> 15 (standard Martini water).
    checkpoint_every_ns : float
        Save a .state/.chk pair after every this many ns of production.

    Returns
    -------
    dict with the paths of the files written.
    """
    wdir = str(wdir)
    os.makedirs(wdir, exist_ok=True)

    platform = Platform.getPlatformByName(params["platform"])
    dt = params["time_step"] * femtosecond
    temperature = params["temperature"] * kelvin
    save_every = params["output_frequency"]
    seed = params["random_seed"] + params.get("replica_id", 0)

    conf = GromacsGroFile(str(gro))
    box_vectors = conf.getPeriodicBoxVectors()
    logger.info(f"Loading topology {top} with box vectors {box_vectors}")
    topology = martini.MartiniTopFile(
        str(top),
        periodicBoxVectors=box_vectors,
        epsilon_r=2.5 if polarizable_water else 15,
    )
    system = topology.create_system(
        nonbonded_cutoff=params["nonbonded_cutoff"] * nanometer,
        remove_com_motion=True
    )

    integrator = LangevinIntegrator(temperature, params["friction"] / picosecond, dt)
    integrator.setRandomNumberSeed(seed)

    logger.info(f"Creating Simulation on {params['platform']} (seed {seed})")
    simulation = Simulation(topology.topology, system, integrator, platform)
    simulation.context.setPositions(conf.getPositions())

    logger.info("Minimizing energy...")
    for i in range(10):
        before = simulation.context.getState(getEnergy=True).getPotentialEnergy()
        simulation.minimizeEnergy(maxIterations=100, tolerance=1.0 * kilojoule_per_mole / nanometer)
        after = simulation.context.getState(getEnergy=True).getPotentialEnergy()
        logger.info(f"minimization round {i}: PE {before} -> {after}")

    total_steps = params["n_nvt_steps"] + params["n_npt_steps"] + params["n_production_steps"]
    state_fpath = os.path.join(wdir, "state.csv")
    simulation.reporters.append(StateDataReporter(
        state_fpath, save_every, step=True, potentialEnergy=True, totalEnergy=True,
        density=True, temperature=True, volume=True, speed=True, remainingTime=True,
        totalSteps=total_steps,
    ))

    simulation.context.setVelocitiesToTemperature(temperature, seed)
    logger.info(f"Running NVT equilibration ({params['n_nvt_steps']} steps)...")
    simulation.step(params["n_nvt_steps"])

    system.addForce(MonteCarloBarostat(params["pressure"] * bar, temperature))
    simulation.context.reinitialize(preserveState=True)
    logger.info(f"Running NPT equilibration ({params['n_npt_steps']} steps)...")
    simulation.step(params["n_npt_steps"])

    xtc_fpath = os.path.join(wdir, "prod.xtc")
    simulation.reporters.append(XTCReporter(xtc_fpath, save_every))

    # production in chunks, including the remainder (the old loop dropped it)
    logger.info(f"Running production for {params['total_npt_time']} ns...")
    steps_per_chunk = math.ceil(checkpoint_every_ns * 1e6 / params["time_step"])
    done, t_prev = 0, 0.0
    while done < params["n_production_steps"]:
        n = min(steps_per_chunk, params["n_production_steps"] - done)
        simulation.step(n)
        done += n
        t_now = done * params["time_step"] / 1e6
        tag = f"prod_{t_prev:g}to{t_now:g}ns"
        simulation.saveState(os.path.join(wdir, f"{tag}.state"))
        simulation.saveCheckpoint(os.path.join(wdir, f"{tag}.chk"))
        t_prev = t_now

    del simulation  # release the GPU context before the analysis runs in this process
    return {"state_csv": state_fpath, "trajectory": xtc_fpath}