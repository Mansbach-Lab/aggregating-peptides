"""
params.py -- one place to read, check and complete the simulation parameters.

Every module used to read the JSON itself with ``params.get(key, default)``.
Key names drifted apart (``cutoff`` vs ``nonbonded_cutoff``, ``step_size`` vs
``time_step``, ``forcefield_opt`` vs ``force_field``...) and a misspelt or
misplaced key silently fell back to a default. 
This file helps to fix these problems by having a centralized spot. 
``load_params``:

* fills in documented defaults for every key the code uses,
* renames old key names (with a warning),
* drops keys that nothing reads (with a warning),
* rejects keys it does not know (with a "did you mean" hint),
* converts "y"/"n"/"True"/"False" strings into real booleans and numbers into
  the right type,
* checks values (ranges, choices, HMR vs time step, switch < cutoff),
* adds derived values every module needs (``frames_per_ns``, step counts...).

The result is a plain ``dict`` so existing ``params["key"]`` code keeps working.

Usage
-----
>>> from aggrepep.params import load_params
>>> aa  = load_params("singleseqparamsAA.json", "all_atom_simulation")
>>> cg  = load_params("singleseqparamsCG.json", "coarse_grained_martini")
>>> run = load_params("singleseqparamsAA.json", "run")      # USE_AA, jobname, n_jobs
>>> aa["frames_per_ns"], aa["n_production_steps"], aa["hydrogen_mass"]
"""

from __future__ import annotations

import copy
import difflib
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

__all__ = ["load_params", "load_config", "validate_params", "save_resolved_params", "ParamsError", "SECTIONS"]


class ParamsError(ValueError):
    """Raised when a params file has unknown keys or invalid values."""


# ---------------------------------------------------------------------------
# type converters
# ---------------------------------------------------------------------------
_TRUE = {"y", "yes", "true", "t", "1", "on"}
_FALSE = {"n", "no", "false", "f", "0", "off", ""}


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in _TRUE | _FALSE:
        return v.strip().lower() in _TRUE
    raise ValueError(f"expected a boolean (true/false or 'y'/'n'), got {v!r}")


def _to_float(v: Any) -> float:
    if isinstance(v, bool):
        raise ValueError(f"expected a number, got {v!r}")
    return float(v)


def _to_int(v: Any) -> int:
    if isinstance(v, bool):
        raise ValueError(f"expected an integer, got {v!r}")
    f = float(v)
    if not f.is_integer():
        raise ValueError(f"expected an integer, got {v!r}")
    return int(f)


def _to_str(v: Any) -> str:
    if not isinstance(v, str):
        raise ValueError(f"expected a string, got {v!r}")
    return v


def _optional(conv: Callable[[Any], Any]) -> Callable[[Any], Any]:
    def _conv(v):
        if v is None or (isinstance(v, str) and v.strip().lower() in {"none", "null", "off", ""}):
            return None
        return conv(v)
    return _conv


def _nested(subschema_name: str) -> Callable[[Any], Any]:
    """Converter for a key whose value is itself a dict of parameters.

    The sub-dict is validated against SUBSCHEMAS[subschema_name] with the same
    rules as a section (renames, defaults, unknown-key rejection), and returned
    as a dict, so consumers keep reading params["dimensionality_reduction"]["method"].
    """
    def _conv(v):
        if not isinstance(v, dict):
            raise ValueError(f"expected a JSON object, got {v!r}")
        sub_errors: list[str] = []
        out = _validate_mapping(v, SUBSCHEMAS[subschema_name], subschema_name,
                                renamed={}, unused=set(), strict=True, errors=sub_errors)
        if sub_errors:                       # report as "parent.child: problem", one per line
            raise ValueError("; ".join(e.replace("'", f"'{subschema_name}.", 1) if e.startswith("'")
                                       else e for e in sub_errors))
        return out
    _conv.subschema = subschema_name
    return _conv


def _path(must_exist: bool = False, suffixes: tuple = ()) -> Callable[[Any], Any]:
    """Converter for a filesystem path, optionally checked for existence/suffix.

    Existence is only checked when CHECK_PATHS is true (see load_params(check_paths=...)),
    so the loader can be used on a machine that does not hold the data files.
    """
    def _conv(v):
        v = _to_str(v)
        if suffixes and not v.endswith(suffixes):
            raise ValueError(f"must end in one of {suffixes}, got {v!r}")
        if must_exist and CHECK_PATHS and not Path(v).is_file():
            raise ValueError(f"file not found: {v} (relative to {Path.cwd()})")
        return v
    return _conv


CHECK_PATHS = True       # module-level switch flipped by load_params(check_paths=False)
REQUIRED = object()      # sentinel: key has no default and must be in the file
_PLACEHOLDER = object()  # internal: value that failed conversion

# ---------------------------------------------------------------------------
# schemas: key -> (converter, default, description)
# ---------------------------------------------------------------------------
AA_SCHEMA: dict[str, tuple] = {
    "arrangement":              (_to_str,   "parallel",      "beta-sheet arrangement: parallel | antiparallel"),
    "force_field":              (_to_str,   "charmm36_2024", "OpenMM force field name (water: <ff>/water.xml)"),
    "salt_concentration":       (_to_float, 0.15,            "NaCl concentration in MOLAR (0.15 = 150 mM)"),
    "positive_ion":             (_to_str,   "Na+",           "cation used by Modeller.addSolvent"),
    "negative_ion":             (_to_str,   "Cl-",           "anion used by Modeller.addSolvent"),
    "temperature":              (_to_float, 310.0,           "K"),
    "pressure":                 (_to_float, 1.0,             "bar"),
    "time_step":                (_to_float, 2.0,             "fs per step; >2 fs requires hydrogen_mass (HMR)"),
    "hydrogen_mass":            (_optional(_to_float), None, "amu for HMR (3-4 typical); null = no HMR"),
    "friction":                 (_to_float, 1.0,             "Langevin friction, 1/ps"),
    "nonbonded_cutoff":         (_to_float, 1.2,             "nm (CHARMM36: 1.2)"),
    "switch_distance":          (_optional(_to_float), 1.0,  "nm, LJ switching start (CHARMM36: 1.0); null = off"),
    "nvt_equilibration_time":   (_to_float, 0.1,             "ns"),
    "npt_equilibration_time":   (_to_float, 0.1,             "ns"),
    "total_npt_time":           (_to_float, 100.0,           "ns of unrestrained NPT production"),
    "output_frequency":         (_to_int,   1000,            "steps between saved frames / state lines"),
    "save_full_system_traj":    (_to_bool,  False,           "True = save the full system trajectory (DCD)"),
    "restraint_force_magnitude": (_to_float, 10.0,           "kcal/mol/A^2, positional restraint during equilibration"),
    "box_padding":              (_to_float, -1.0,            "nm; <0 = use the box written by sequence_to_structure"),
    "platform":                 (_to_str,   "CUDA",          "OpenMM platform: CUDA | OpenCL | HIP | CPU | Reference"),
    "random_seed":              (_to_int,   42,              "base seed; replica r uses random_seed + r"),
    "neutralize_termini":       (_to_bool,  False,           "neutral NH2/CONH2 termini via psfgen + VMD"),
    "checkpoint_fname":         (_optional(_to_str), None, "checkpoint file name; null = no checkpoint read"),
}

CG_SCHEMA: dict[str, tuple] = {
    "arrangement":              (_to_str,   "parallel",      "beta-sheet arrangement: parallel | antiparallel"),
    "force_field_path":         (_to_str,   "data/cg_simulations/martini", "directory with Martini .itp files"),
    "temperature":              (_to_float, 310.0,           "K"),
    "pressure":                 (_to_float, 1.0,             "bar"),
    "time_step":                (_to_float, 20.0,            "fs per step"),
    "friction":                 (_to_float, 10.0,            "Langevin friction, 1/ps"),
    "nonbonded_cutoff":         (_to_float, 1.1,             "nm (1.1 is default for martini_openmm)"),
    "nvt_equilibration_time":   (_to_float, 1.0,             "ns"),
    "npt_equilibration_time":   (_to_float, 1.0,             "ns"),
    "total_npt_time":           (_to_float, 500.0,           "ns of production"),
    "output_frequency":         (_to_int,   5000,            "steps between saved frames"),
    "neutral_nterminus":        (_to_bool,  False,           "neutral N-terminus in martinize2"),
    "neutral_cterminus":        (_to_bool,  False,           "neutral C-terminus in martinize2"),
    "platform":                 (_to_str,   "CUDA",          "OpenMM platform"),
    "random_seed":              (_to_int,   42,              "base seed; replica r uses random_seed + r"),
    "nmol":                     (_to_int,   64,              "number of peptides inserted"),
    "box_L":                    (_to_float, 13.3,            "nm, cubic box edge"),
    "venv_dir":                 (_to_str,   REQUIRED,        "venv used by the CG setup bash script"),
    "overwrite":                (_to_bool,  False,           "allow re-using an existing output directory"),
}

RUN_SCHEMA: dict[str, tuple] = {
    "USE_AA":  (_to_bool, False,        "true = all-atom pathway, false = coarse-grained"),
    "jobname": (_to_str,  "sim_driver", "prefix for the driver summary pickle"),
    "n_jobs":  (_optional(_to_int), None, "replicates per sequence (CLI --n_jobs wins)"),
}

# nested sub-dict of GENERATIVE_MODEL_SCHEMA
DIM_REDUCTION_SCHEMA: dict[str, tuple] = {
    "method":       (_to_str, "identity", "identity | pca | kernel_pca (case-insensitive)"),
    "n_components": (_optional(_to_int), None,
                     "latent dimensions kept; required for pca/kernel_pca, ignored for identity"),
}

GENERATIVE_MODEL_SCHEMA: dict[str, tuple] = {
    "ckpt_fpath":               (_path(must_exist=True), REQUIRED, "TransVAE checkpoint"),
    "char_dict_fpath":          (_path(must_exist=True), REQUIRED, "pickled character dictionary"),
    "encoded_train_data_fpath": (_path(must_exist=True, suffixes=(".pt", ".npy")), REQUIRED,
                                 "encoded training set used to fit the dimensionality reducer"),
    "tgt_len":                  (_to_int, REQUIRED, "max sequence length the decoder emits"),
    "dimensionality_reduction": (_nested("dimensionality_reduction"), {},
                                 "{method, n_components}"),
}

BAYES_OPT_SCHEMA: dict[str, tuple] = {
    "jobname":                 (_to_str, "bo_run", "prefix for the BO results pickle"),
    "initial_dataset_fpath":   (_path(must_exist=True, suffixes=(".csv",)), REQUIRED,
                                "CSV with sequence, fidelity and score columns"),
    "iterations":              (_to_int, 2, "number of BO iterations (suggest -> evaluate -> refit)"),
    "n_initialization_points": (_to_int, 2, "rows encoded at once; TransVAE BATCH_SIZE for encoding"),
    "batch_size":              (_to_int, 1, "candidates suggested per iteration (q)"),
    "num_restarts":            (_optional(_to_int), None, "acquisition optimizer restarts; null = BO default"),
    "raw_samples":             (_optional(_to_int), None, "acquisition raw samples; null = BO default"),
    "random_seed":             (_to_int, 42, "seed for torch/numpy inside the BO loop"),
    "high_fidelity_threshold": (_to_float, 0.5, "fidelity column >= this runs the all-atom pathway"),
}

SUBSCHEMAS = {"dimensionality_reduction": DIM_REDUCTION_SCHEMA}

SECTIONS = {
    "all_atom_simulation": AA_SCHEMA,
    "coarse_grained_martini": CG_SCHEMA,
    "run": RUN_SCHEMA,
    "generative_model": GENERATIVE_MODEL_SCHEMA,
    "bayesian_optimization": BAYES_OPT_SCHEMA,
}
_ALIASES = {"aa": "all_atom_simulation", "cg": "coarse_grained_martini", "top": "run",
            "gm": "generative_model", "bo": "bayesian_optimization"}

# old name -> current name
RENAMED = {
    "all_atom_simulation": {
        "cutoff": "nonbonded_cutoff",
        "step_size": "time_step",
        "forcefield_opt": "force_field",
        "report_every_X_steps": "output_frequency",
        "temperature_coupling": "friction",
        "platform_name": "platform",
    },
    "coarse_grained_martini": {
        "step_size": "time_step",
        "temperature_coupling": "friction",
        "platform_name": "platform",
    },
    "run": {},
    "generative_model": {},
    # the BO class reads SHOUTING_CASE; the files mix cases. Canonical form is lower_case.
    "bayesian_optimization": {
        "N_INITIALIZATION_POINTS": "n_initialization_points",
        "BATCH_SIZE": "batch_size",
        "NUM_RESTARTS": "num_restarts",
        "RAW_SAMPLES": "raw_samples",
        "PROBLEM_DIM": "problem_dim_IGNORED",   # derived from n_components; see _check
    },
}

# keys that appear in existing params files but that no code reads -> dropped with a warning
UNUSED = {
    "all_atom_simulation": {
        "number_of_steps", "integration_method", "coulomb_type", "vdw_type", "constraints",
        "thermostat", "barostat", "trajectory_file", "energy_file", "total_equilibration_time",
    },
    "coarse_grained_martini": {
        "number_of_steps", "integration_method", "coulomb_type", "vdw_type", "constraints",
        "trajectory_file", "state_file",
    },
    "run": set(),
    "generative_model": {"model_type"},
    "bayesian_optimization": {"acquisition_function", "initial_samples", "bounds",
                              "optimization_metric", "problem_dim_IGNORED"},
}

# top-level keys holding their own validated sections
_PASSTHROUGH_TOP = {"generative_model", "bayesian_optimization"}

_PLATFORMS = {"CUDA", "OpenCL", "HIP", "CPU", "Reference"}
_DIM_REDUCTION_METHODS = {"identity", "pca", "kernel_pca"}


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def load_params(path: str | Path, section: str, overrides: dict | None = None,
                strict: bool = True, check_paths: bool = True) -> dict:
    """
    Read one section of a params JSON file and return a complete, checked dict.

    Parameters
    ----------
    path : str or Path
        The params JSON. Either the full file (with "all_atom_simulation",
        "coarse_grained_martini", "USE_AA", ... at the top level) or a file that
        only contains the keys of one section.
    section : str
        "all_atom_simulation" (alias "aa"), "coarse_grained_martini" (alias "cg"),
        or "run" (alias "top": USE_AA, jobname, n_jobs).
    overrides : dict, optional
        Values that win over the file (e.g. from the command line or smoke-test
        mode). They go through the same renaming, conversion and checks.
    strict : bool, default True
        If True, unknown keys raise ParamsError. If False they are only logged
        and dropped -- use this only while migrating old files.

    Returns
    -------
    dict
        Every key in the section schema, converted to its type, plus derived keys:
        "params_file", "section", and for the simulation sections
        "ps_per_frame", "frames_per_ns", "n_nvt_steps", "n_npt_steps",
        "n_production_steps" (and "volume_nm3" for CG).

    Raises
    ------
    ParamsError
        Unknown key, missing required key, unconvertible value or failed check.
        All problems in the section are reported together.
    """
    global CHECK_PATHS
    path = Path(path)
    section = _ALIASES.get(section, section)
    if section not in SECTIONS:
        raise ParamsError(f"unknown section {section!r}; choose from {sorted(SECTIONS)} or {sorted(_ALIASES)}")

    with open(path) as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ParamsError(f"{path}: top level must be a JSON object")

    raw = _extract_section(data, section, path, strict)
    if overrides:
        raw.update(overrides)

    _prev, CHECK_PATHS = CHECK_PATHS, check_paths
    try:
        params = validate_params(raw, section, strict=strict, source=str(path))
    finally:
        CHECK_PATHS = _prev
    params["params_file"] = str(path)
    return params


def validate_params(raw: dict, section: str, strict: bool = True, source: str = "<dict>") -> dict:
    """Apply renames, defaults, type conversion, checks and derived values to a dict.

    Use this directly when you change a loaded dict (e.g. smoke-test overrides)
    and want it re-checked and the derived values recomputed.
    """
    section = _ALIASES.get(section, section)
    schema = SECTIONS[section]
    errors: list[str] = []
    raw = _apply_renames(dict(raw), section, source, errors)

    # derived/bookkeeping keys from an earlier validate_params pass are recomputed, not "unknown"
    params_file = raw.get("params_file")
    for k in _DERIVED_KEYS:
        raw.pop(k, None)

    params = _validate_mapping(raw, schema, f"{source} [{section}]", RENAMED[section],
                               UNUSED[section], strict, errors,
                               quiet_defaults=(section == "run"))

    _check(params, section, errors)   # only checks keys that converted cleanly
    if errors:
        raise ParamsError(f"{source} [{section}] has {len(errors)} problem(s):\n  - " + "\n  - ".join(errors))

    if section != "run":
        _add_derived(params, section)
    params["section"] = section
    if params_file is not None:
        params["params_file"] = params_file
    return params


def _validate_mapping(raw: dict, schema: dict, source: str, renamed: dict, unused: set,
                      strict: bool = True, errors: list | None = None,
                      quiet_defaults: bool = False) -> dict:
    """Apply renames, unknown-key rejection, defaults and type conversion to one mapping.

    Shared by validate_params (whole sections) and _nested (sub-dicts). Problems are
    appended to `errors` when given, otherwise raised as a ParamsError straight away.
    """
    own_errors = errors is None
    errors = [] if own_errors else errors
    raw = dict(raw)
    for old, new in renamed.items():
        if old in raw and new not in raw:
            logger.warning(f"{source}: '{old}' is an old name, reading it as '{new}' (rename it in the file)")
            raw[new] = raw.pop(old)

    for key in raw:
        if key in schema:
            continue
        if key in unused:
            logger.warning(f"{source}: '{key}' is not used by any code; ignoring it (delete it from the file)")
        else:
            hint = difflib.get_close_matches(key, list(schema), n=1)
            msg = f"unknown key '{key}'" + (f" (did you mean '{hint[0]}'?)" if hint else "")
            if strict:
                errors.append(msg)
            else:
                logger.warning(f"{source}: {msg}; ignoring it")

    out: dict[str, Any] = {}
    for key, (conv, default, _desc) in schema.items():
        if key in raw:
            try:
                out[key] = conv(raw[key])
            except (TypeError, ValueError) as exc:
                errors.append(f"'{key}': {exc}")
        elif default is REQUIRED:
            errors.append(f"missing required key '{key}'")
        else:
            out[key] = copy.deepcopy(default)
            # a nested default of {} still has to go through its sub-schema
            if isinstance(default, dict) and getattr(conv, "subschema", None):
                try:
                    out[key] = conv(default)
                except (TypeError, ValueError) as exc:
                    errors.append(f"'{key}': {exc}")
            if not quiet_defaults:
                logger.info(f"{source}: '{key}' not set, using default {default!r}")

    if own_errors and errors:
        raise ParamsError(f"{source} has {len(errors)} problem(s):\n  - " + "\n  - ".join(errors))
    return out


def load_config(path: str | Path, sections=("all_atom_simulation", "coarse_grained_martini"),
                overrides: dict | None = None, strict: bool = True,
                check_paths: bool = True) -> dict:
    """
    Load a whole params file into the nested dict the drivers already use.

    Returns
    -------
    dict with
        "USE_AA", "jobname", "n_jobs"     -- validated "run" keys (real types)
        "<section>" for each name in `sections` -- the output of load_params()
        "params_file"                     -- the path that was read

    Parameters
    ----------
    sections : iterable of str
        Sections to load and validate. Pass only the ones you will use, so a missing
        key in another section cannot stop the run (e.g. ("all_atom_simulation",) for
        a plain AA batch; ("all_atom_simulation", "coarse_grained_martini",
        "generative_model", "bayesian_optimization") for main_driver's BO loop, which
        switches pathways between iterations).
    overrides : dict, optional
        {"<section name>": {...}, "run": {...}}; each inner dict is passed to
        load_params(..., overrides=...).
    check_paths : bool
        Check that the generative-model and initial-dataset files exist. Set False to
        validate a params file on a machine that does not hold the data.
    """
    overrides = overrides or {}
    path = Path(path)
    cfg = load_params(path, "run", overrides=overrides.get("run"), strict=strict)
    cfg.pop("section", None)
    for sec in sections:
        sec = _ALIASES.get(sec, sec)
        cfg[sec] = load_params(path, sec, overrides=overrides.get(sec), strict=strict,
                               check_paths=check_paths)
    _link_bo_and_generative_model(cfg)
    cfg["params_file"] = str(path)
    return cfg


def _link_bo_and_generative_model(cfg: dict) -> None:
    """Fill the BO settings that depend on the generative model, and cross-check them.

    The BO searches over the latent space the generative model produces, so the number
    of design dimensions (PROBLEM_DIM) is the reducer's n_components. Hard-coding it in
    the driver silently breaks whenever n_components changes.
    """
    bo, gm = cfg.get("bayesian_optimization"), cfg.get("generative_model")
    if not isinstance(bo, dict) or not isinstance(gm, dict):
        return
    latent_dim = gm.get("latent_dim")
    if latent_dim is None:
        logger.warning("dimensionality_reduction.method is 'identity', so the latent dimension "
                       "is the model's own d_latent and is only known once the checkpoint is "
                       "loaded: set bayesian_optimization PROBLEM_DIM from "
                       "generative_model.d_latent after loading it")
        return
    bo["PROBLEM_DIM"] = latent_dim
    bo["problem_dim"] = latent_dim
    logger.info(f"BO design dimensions set from dimensionality_reduction.n_components: {latent_dim}")


def save_resolved_params(params: dict, out_path: str | Path) -> None:
    """Write the fully resolved parameters (defaults + derived values) as JSON.

    Call it once per replica in its output directory so every run records the
    exact values it used.
    """
    with open(out_path, "w") as fh:
        json.dump(params, fh, indent=2, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------
_DERIVED_KEYS = {"params_file", "section", "ps_per_frame", "frames_per_ns", "n_nvt_steps",
                 "n_npt_steps", "n_production_steps", "volume_nm3"}


def _extract_section(data: dict, section: str, path: Path, strict: bool) -> dict:
    sim_sections = {"all_atom_simulation", "coarse_grained_martini"}
    is_full_file = bool(sim_sections & data.keys()) or "USE_AA" in data

    if section == "run":
        if not is_full_file:
            raise ParamsError(f"{path}: 'run' keys (USE_AA, ...) live in a full params file")
        top = {}
        for k, v in data.items():
            if k in sim_sections or k in _PASSTHROUGH_TOP:
                continue
            top[k] = v
        # jobname used to live (unread) inside bayesian_optimization
        bo = data.get("bayesian_optimization", {})
        if "jobname" not in top and isinstance(bo, dict) and "jobname" in bo:
            logger.warning(f"{path}: using bayesian_optimization.jobname as the run jobname; "
                           f"move 'jobname' to the top level")
            top["jobname"] = bo["jobname"]
        return top

    if is_full_file:
        if section not in data:
            raise ParamsError(f"{path}: no '{section}' section in this file")
        sub = data[section]
        if not isinstance(sub, dict):
            raise ParamsError(f"{path}: '{section}' must be a JSON object")
        return dict(sub)
    return dict(data)  # file holds just this section's keys


def _apply_renames(raw: dict, section: str, source: str, errors: list[str]) -> dict:
    for old, new in RENAMED[section].items():
        if old not in raw:
            continue
        if new in raw:
            errors.append(f"both '{old}' (old name) and '{new}' are set; keep only '{new}'")
            raw.pop(old)
            continue
        logger.warning(f"{source} [{section}]: '{old}' is an old name, reading it as '{new}' "
                       f"(rename it in the file)")
        raw[new] = raw.pop(old)
    return raw


def _check(p: dict, section: str, errors: list[str]) -> None:
    schema = SECTIONS[section]
    if any(k not in p for k in schema):          # some value failed conversion: check what we can
        p = {**{k: _PLACEHOLDER for k in schema}, **p}

    def ok(*keys):
        return all(p[k] is not _PLACEHOLDER for k in keys)

    def positive(*keys):
        for k in keys:
            if ok(k) and not p[k] > 0:
                errors.append(f"'{k}' must be > 0, got {p[k]}")

    def non_negative(*keys):
        for k in keys:
            if ok(k) and p[k] < 0:
                errors.append(f"'{k}' must be >= 0, got {p[k]}")

    if section == "run":
        if ok("n_jobs") and p["n_jobs"] is not None and p["n_jobs"] < 1:
            errors.append(f"'n_jobs' must be >= 1, got {p['n_jobs']}")
        return

    if section == "generative_model":
        if ok("tgt_len") and p["tgt_len"] < 1:
            errors.append(f"'tgt_len' must be >= 1, got {p['tgt_len']}")
        dr = p.get("dimensionality_reduction")
        if isinstance(dr, dict):
            dr["method"] = str(dr.get("method", "identity")).lower()
            if dr["method"] not in _DIM_REDUCTION_METHODS:
                errors.append(f"'dimensionality_reduction.method' must be one of "
                              f"{sorted(_DIM_REDUCTION_METHODS)}, got {dr['method']!r}")
            elif dr["method"] == "identity":
                if dr["n_components"] is not None:
                    logger.warning("dimensionality_reduction.n_components is ignored when "
                                   "method is 'identity' (the model's own d_latent is used)")
            elif dr["n_components"] is None:
                errors.append(f"'dimensionality_reduction.n_components' is required when method "
                              f"is {dr['method']!r}")
            elif dr["n_components"] < 1:
                errors.append(f"'dimensionality_reduction.n_components' must be >= 1, "
                              f"got {dr['n_components']}")
        return

    if section == "bayesian_optimization":
        positive("iterations", "n_initialization_points", "batch_size")
        for k in ("num_restarts", "raw_samples"):
            if ok(k) and p[k] is not None and p[k] < 1:
                errors.append(f"'{k}' must be >= 1 or null, got {p[k]}")
        if ok("high_fidelity_threshold") and not 0.0 <= p["high_fidelity_threshold"] <= 1.0:
            errors.append(f"'high_fidelity_threshold' must be between 0 and 1, "
                          f"got {p['high_fidelity_threshold']}")
        return

    positive("temperature", "pressure", "time_step", "friction", "total_npt_time", "output_frequency")
    non_negative("nvt_equilibration_time", "npt_equilibration_time")
    if ok("platform") and p["platform"] not in _PLATFORMS:
        errors.append(f"'platform' must be one of {sorted(_PLATFORMS)}, got {p['platform']!r}")

    if section == "all_atom_simulation":
        positive("nonbonded_cutoff", "restraint_force_magnitude")
        non_negative("salt_concentration")
        if ok("arrangement") and p["arrangement"] not in {"parallel", "antiparallel"}:
            errors.append(f"'arrangement' must be 'parallel' or 'antiparallel', got {p['arrangement']!r}")
        if ok("salt_concentration") and p["salt_concentration"] > 5:
            errors.append(f"'salt_concentration' is in molar; {p['salt_concentration']} M looks like mM")
        sw, rc = p["switch_distance"], p["nonbonded_cutoff"]
        if ok("switch_distance", "nonbonded_cutoff") and sw is not None and not 0 < sw < rc:
            errors.append(f"'switch_distance' ({sw} nm) must be > 0 and < nonbonded_cutoff ({rc} nm)")

        # hydrogen mass repartitioning
        if ok("hydrogen_mass") and p["hydrogen_mass"] is not None and not 1.0 <= p["hydrogen_mass"] <= 5.0:
            errors.append(f"'hydrogen_mass' should be between 1 and 5 amu (3-4 typical), got {p['hydrogen_mass']}")
        if not ok("hydrogen_mass", "time_step"):
            return
        hm, dt = p["hydrogen_mass"], p["time_step"]
        if dt > 2.0 + 1e-9 and hm is None:
            errors.append(f"'time_step' {dt} fs > 2 fs needs hydrogen mass repartitioning: "
                          f"set 'hydrogen_mass' (e.g. 4.0)")
        if dt > 4.0 + 1e-9:
            errors.append(f"'time_step' {dt} fs is above the ~4 fs limit for HMR + HBonds constraints")
        if hm is not None and dt > 2.0 + 1e-9 and hm < 3.0:
            logger.warning(f"hydrogen_mass {hm} amu with a {dt} fs step is aggressive; 3-4 amu is typical")
        if hm is not None and dt <= 2.0 + 1e-9:
            logger.info(f"HMR on (hydrogen_mass={hm} amu) with a {dt} fs step; you could use 4 fs")

    if section == "coarse_grained_martini":
        positive("nmol", "box_L")
        if ok("time_step") and p["time_step"] > 40:
            errors.append(f"'time_step' {p['time_step']} fs is above the usual Martini range (20-30 fs)")


def _add_derived(p: dict, section: str) -> None:
    if section == "bayesian_optimization":
        # MultiFidelityBO_Wu2019KG reads SHOUTING_CASE keys; emit them so it can be
        # handed this dict directly. PROBLEM_DIM is cross-section -> set by load_config.
        p["BATCH_SIZE"] = p["batch_size"]
        if p["num_restarts"] is not None:
            p["NUM_RESTARTS"] = p["num_restarts"]
        if p["raw_samples"] is not None:
            p["RAW_SAMPLES"] = p["raw_samples"]
        p["N_INITIALIZATION_POINTS"] = p["n_initialization_points"]   # read by GenerativeModelWrapper
        return
    if section == "generative_model":
        dr = p["dimensionality_reduction"]
        # the number of design dimensions the BO searches over, when it is knowable here
        p["latent_dim"] = dr["n_components"] if dr["method"] != "identity" else None
        return

    dt_fs = p["time_step"]
    ps_per_frame = p["output_frequency"] * dt_fs / 1000.0
    p["ps_per_frame"] = ps_per_frame
    p["frames_per_ns"] = 1000.0 / ps_per_frame
    steps = lambda ns: int(math.ceil(ns * 1e6 / dt_fs))   # ns -> fs -> steps
    p["n_nvt_steps"] = steps(p["nvt_equilibration_time"])
    p["n_npt_steps"] = steps(p["npt_equilibration_time"])
    p["n_production_steps"] = steps(p["total_npt_time"])
    if section == "coarse_grained_martini":
        p["volume_nm3"] = p["box_L"] ** 3
    if p["n_production_steps"] % p["output_frequency"]:
        logger.warning(f"total_npt_time is not a whole number of frames "
                       f"({p['n_production_steps']} steps / output_frequency {p['output_frequency']})")


if __name__ == "__main__":
    # python -m aggrepep.params my_params.json [section]  -> prints the resolved section(s)
    import sys
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    fpath = sys.argv[1]
    secs = sys.argv[2:] or ["run", "all_atom_simulation", "coarse_grained_martini"]
    for s in secs:
        try:
            print(f"== {s}\n" + json.dumps(load_params(fpath, s), indent=2, default=str))
        except ParamsError as e:
            print(f"== {s}\nERROR: {e}")