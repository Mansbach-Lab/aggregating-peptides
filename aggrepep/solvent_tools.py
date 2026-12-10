"""
solvent_tools.py -- remove water molecules from between the two beta-sheets
of a stacked-sheet ("nanofibre") model.

Geometry
--------
The fibre runs along `fibre_axis` (the builder stacks strands along z and the
box is periodic along it). The two sheets are found automatically from the
protein chains (or given explicitly). From them we build a local frame:

    f : fibre axis (strand stacking direction)
    n : sheet normal, pointing from sheet A to sheet B
    u : f x n, the in-sheet direction along the peptide length

A water is "inter-sheet" when its oxygen lies
    * between the two backbone (N, CA, C) planes along n, shrunk by `margin_nm`
      on each side, and
    * within the backbone extent along u, widened by `edge_margin_nm`, and
    * (only if `periodic_fibre=False`) within the backbone extent along f.
Distances use the minimum image convention (orthorhombic boxes only).

Two operations use that slab:
* remove_intersheet_waters_*  deletes whole water molecules in the slab.
* remove_intersheet_ions_*    MOVES ions out of the slab instead of deleting
  them: each one swaps places with a bulk water, so atom count, order, charge
  and salt concentration are unchanged. Run it first; the waters that were
  swapped into the slab are then removed by remove_intersheet_waters_*.

Where to call it
----------------
* Normal termini (OpenMM Modeller route): in equilibration.run_equilibration,
  right after modeller.addSolvent(...) and before forcefield.createSystem(...):
      remove_intersheet_ions_modeller(modeller)
      remove_intersheet_waters_modeller(modeller)
* Neutralized termini (VMD/psfgen route): after sequence_to_structure has
  written assembly.psf/.pdb and before make_simulation_from_psf(...):
      remove_intersheet_ions_psf("assembly.psf", "assembly.pdb", box_nm, "assembly_ionsout.pdb")
      remove_intersheet_waters_psf("assembly.psf", "assembly_ionsout.pdb", box_nm,
                                   "assembly_dry.psf", "assembly_dry.pdb")

Caution: if the sheets are far apart (backbone separation > ~1.2 nm) removing
this water leaves a cavity that collapses suddenly once position restraints
are released. A warning is logged in that case.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Hashable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "WATER_RESNAMES", "ION_RESNAMES", "IntersheetSelection",
    "IntersheetIonMove", "find_intersheet_waters", "remove_intersheet_waters_modeller", "remove_intersheet_waters_psf",
    "remove_intersheet_ions_modeller", "remove_intersheet_ions_psf",
]

WATER_RESNAMES = {"HOH", "WAT", "TIP3", "TIP3P", "T3P", "SOL", "SPC", "TP3M"}
ION_RESNAMES = {"NA", "CL", "SOD", "CLA", "POT", "K", "MG", "CAL", "ZN2", "NA+", "CL-"}
BACKBONE_NAMES = ("N", "CA", "C")
_AXES = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
CAVITY_WARNING_NM = 1.2   # backbone-backbone separation above which removal leaves a void


@dataclass
class IntersheetSelection:
    """Result of find_intersheet_waters (positions in nm)."""
    water_oxygen_idx: np.ndarray          # indices (into the coordinate array) of selected water O
    ion_idx_in_slab: np.ndarray           # ions found in the slab (not removed)
    sheets: list                          # [keys of sheet A chains, keys of sheet B chains]
    fibre_axis: np.ndarray
    sheet_normal: np.ndarray
    backbone_separation_nm: float         # distance between the two backbone planes along n
    slab_volume_nm3: float
    n_waters_total: int
    centre: np.ndarray | None = None      # midpoint between the two sheets (frame origin)
    notes: list = field(default_factory=list)

    @property
    def n_selected(self) -> int:
        return int(len(self.water_oxygen_idx))

    def summary(self) -> str:
        frac = self.n_selected / max(self.n_waters_total, 1)
        dens = self.n_selected / self.slab_volume_nm3 if self.slab_volume_nm3 > 0 else float("nan")
        return (f"inter-sheet waters: {self.n_selected} of {self.n_waters_total} ({100*frac:.1f}%) | "
                f"backbone separation {self.backbone_separation_nm:.2f} nm | slab {self.slab_volume_nm3:.1f} nm^3 "
                f"({dens:.1f} waters/nm^3; bulk ~33) | ions in slab: {len(self.ion_idx_in_slab)}")


# ---------------------------------------------------------------------------
# geometric core
# ---------------------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, float)
    nrm = np.linalg.norm(v)
    if nrm == 0:
        raise ValueError("zero-length vector")
    return v / nrm


def _min_image(d, box):
    if box is None:
        return d
    return d - box * np.round(d / box)


def _split_into_two_sheets(cents: dict, f: np.ndarray):
    """Split chains into two sheets: project chain centroids onto the plane
    perpendicular to the fibre axis and cut along their first principal axis."""
    keys = list(cents)
    P = np.array([cents[k] for k in keys])
    P = P - np.outer(P @ f, f)                       # drop the fibre-axis component
    P0 = P - P.mean(0)
    _, _, vt = np.linalg.svd(P0, full_matrices=False)
    s = P0 @ vt[0]
    a = [k for k, v in zip(keys, s) if v < 0]
    b = [k for k, v in zip(keys, s) if v >= 0]
    if not a or not b:
        raise ValueError("could not split the chains into two sheets; pass `sheets=` explicitly")
    gap = min(v for v in s if v >= 0) - max(v for v in s if v < 0)
    spread = max(np.ptp([v for v in s if v < 0]), np.ptp([v for v in s if v >= 0]))
    if gap < 2 * spread:
        logger.warning(f"sheet assignment is ambiguous (gap {gap:.2f} nm vs within-sheet spread "
                       f"{spread:.2f} nm); check the result or pass `sheets=`")
    return a, b


def find_intersheet_waters(xyz_nm: np.ndarray,
                           box_nm: Sequence[float] | None,
                           backbone_by_chain: dict[Hashable, np.ndarray],
                           water_oxygen_idx: np.ndarray,
                           ion_idx: np.ndarray | None = None,
                           sheets: Sequence[Sequence[Hashable]] | None = None,
                           fibre_axis: str | Sequence[float] = "z",
                           margin_nm: float = 0.0,
                           edge_margin_nm: float = 0.0,
                           periodic_fibre: bool = True,
                           warn_cavity: bool = True) -> IntersheetSelection:
    """
    Select water oxygens that sit between two beta-sheets.

    Parameters
    ----------
    xyz_nm : (N, 3) array of all atom positions, nm.
    box_nm : (3,) orthorhombic box edge lengths in nm, or None for no PBC.
    backbone_by_chain : {chain key: indices of that chain's N/CA/C atoms}.
    water_oxygen_idx : indices of water oxygens (one per water molecule).
    ion_idx : indices of ions (reported if in the slab, never removed).
    sheets : optional [[chain keys of sheet A], [chain keys of sheet B]].
        Default: automatic two-way split of the chains.
    fibre_axis : "x" | "y" | "z" or a 3-vector. The builder stacks along z.
    margin_nm : shrink the slab by this much from each backbone plane
        (>0 keeps water right next to the backbone; <0 reaches past it).
    edge_margin_nm : widen (>0) or narrow (<0) the slab past the ends of the
        peptides along their length.
    periodic_fibre : True if the fibre is infinite through the periodic box
        (no limit along the fibre axis). False limits the slab to the stack length.
    warn_cavity : log a warning when the sheets are far enough apart that removing
        their water would leave a void (set False when only ions are removed).
    """
    xyz = np.asarray(xyz_nm, float)
    box = None if box_nm is None else np.asarray(box_nm, float)
    f = _AXES[fibre_axis] if isinstance(fibre_axis, str) else _unit(fibre_axis)
    notes = []

    # chain centroids (chains are assumed whole, as written by the builder / solvation tools)
    cents = {k: xyz[np.asarray(i)].mean(0) for k, i in backbone_by_chain.items() if len(i)}
    if len(cents) < 2:
        raise ValueError("need at least two protein chains with backbone atoms")
    if sheets is None:
        sheet_a, sheet_b = _split_into_two_sheets(cents, f)
    else:
        sheet_a, sheet_b = list(sheets[0]), list(sheets[1])
    idx_a = np.concatenate([np.asarray(backbone_by_chain[k]) for k in sheet_a])
    idx_b = np.concatenate([np.asarray(backbone_by_chain[k]) for k in sheet_b])

    # local frame: n points from sheet A to sheet B, perpendicular to the fibre
    ca, cb = xyz[idx_a].mean(0), xyz[idx_b].mean(0)
    d_ab = _min_image(cb - ca, box)
    n = _unit(d_ab - (d_ab @ f) * f)
    u = np.cross(f, n)
    centre = ca + 0.5 * d_ab

    def frame(idx):
        d = _min_image(xyz[idx] - centre, box)
        return d @ n, d @ u, d @ f

    sa, ta, za = frame(idx_a)
    sb, tb, zb = frame(idx_b)
    plane_a, plane_b = float(sa.mean()), float(sb.mean())
    separation = plane_b - plane_a
    lo, hi = plane_a + margin_nm, plane_b - margin_nm
    if hi <= lo:
        raise ValueError(f"margin_nm={margin_nm} leaves no slab (backbone separation {separation:.2f} nm)")
    t_all, z_all = np.concatenate([ta, tb]), np.concatenate([za, zb])
    tmin, tmax = t_all.min() - edge_margin_nm, t_all.max() + edge_margin_nm
    zmin, zmax = z_all.min(), z_all.max()

    def in_slab(idx):
        if len(idx) == 0:
            return np.zeros(0, bool)
        s, t, z = frame(idx)
        m = (s > lo) & (s < hi) & (t > tmin) & (t < tmax)
        if not periodic_fibre:
            m &= (z > zmin) & (z < zmax)
        return m

    wO = np.asarray(water_oxygen_idx, int)
    sel = wO[in_slab(wO)]
    ions = np.asarray(ion_idx if ion_idx is not None else [], int)
    ions_in = ions[in_slab(ions)]

    if periodic_fibre:
        if box is None:
            raise ValueError("periodic_fibre=True needs box_nm")
        fibre_len = float(abs(box @ np.abs(f)))   # box length along an axis-aligned fibre
    else:
        fibre_len = float(zmax - zmin)
    slab_vol = (hi - lo) * (tmax - tmin) * fibre_len

    if warn_cavity and separation > CAVITY_WARNING_NM:
        msg = (f"backbone planes are {separation:.2f} nm apart (dry zippers ~0.8-1.1 nm): removing "
               f"{len(sel)} waters will leave a cavity that collapses when restraints are released. "
               f"Consider building the sheets closer together instead.")
        logger.warning(msg)
        notes.append(msg)
    if len(ions_in):
        notes.append(f"{len(ions_in)} ion(s) lie in the slab (remove_intersheet_ions_* removes them)")

    return IntersheetSelection(sel, ions_in, [sheet_a, sheet_b], f, n, separation,
                               slab_vol, len(wO), centre=centre, notes=notes)


# ---------------------------------------------------------------------------
# reading the two kinds of input into one common form
# ---------------------------------------------------------------------------
def _orthorhombic_lengths_nm(vecs) -> np.ndarray:
    from openmm.unit import is_quantity, nanometer
    if vecs is None:
        raise ValueError("the topology has no periodic box")
    rows = vecs.value_in_unit(nanometer) if is_quantity(vecs) else [v.value_in_unit(nanometer) for v in vecs]
    m = np.array([[float(c) for c in row] for row in rows])
    if np.abs(m - np.diag(np.diag(m))).max() > 1e-6:
        raise NotImplementedError("only orthorhombic boxes are supported")
    return np.diag(m).copy()


@dataclass
class _System:
    xyz: np.ndarray                 # (N, 3) nm
    box: np.ndarray                 # (3,) nm
    backbone: dict                  # chain key -> backbone atom indices
    water_O: np.ndarray             # one oxygen index per water
    water_atoms: dict               # water O index -> all atom indices of that water
    water_res: dict                 # water O index -> residue object
    ions: np.ndarray                # ion atom indices


def _collect_modeller(modeller) -> _System:
    from openmm.unit import nanometer
    top = modeller.topology
    xyz = np.array(modeller.getPositions().value_in_unit(nanometer))
    box = _orthorhombic_lengths_nm(top.getPeriodicBoxVectors())
    backbone, water_O, water_atoms, water_res, ions = {}, [], {}, {}, []
    for chain in top.chains():
        bb = [a.index for res in chain.residues()
              if any(a.name == "CA" for a in res.atoms())
              for a in res.atoms() if a.name in BACKBONE_NAMES]
        if bb:
            backbone[chain.index] = np.array(bb)
    for res in top.residues():
        name = res.name.upper()
        if name in WATER_RESNAMES:
            o = [a.index for a in res.atoms() if a.element is not None and a.element.symbol == "O"]
            if o:
                water_O.append(o[0]); water_res[o[0]] = res
                water_atoms[o[0]] = [a.index for a in res.atoms()]
        elif name in ION_RESNAMES:
            ions.extend(a.index for a in res.atoms())
    return _System(xyz, box, backbone, np.array(water_O, int), water_atoms, water_res, np.array(ions, int))


def _collect_psf(psf_in: str, pdb_in: str, box_nm):
    import parmed as pmd
    struct = pmd.load_file(psf_in)
    crd = pmd.load_file(pdb_in)
    if len(crd.atoms) != len(struct.atoms):
        raise ValueError(f"{pdb_in} has {len(crd.atoms)} atoms but {psf_in} has {len(struct.atoms)}")
    struct.coordinates = crd.coordinates
    if box_nm is None:
        if crd.box is None:
            raise ValueError("no box given and none in the PDB")
        box_nm = np.asarray(crd.box[:3]) / 10.0
    box_nm = np.asarray(box_nm, float)

    backbone, water_O, water_atoms, water_res, ions = {}, [], {}, {}, []
    for res in struct.residues:
        name = res.name.upper()
        if any(a.name == "CA" for a in res.atoms):
            key = getattr(res, "segid", "") or res.chain
            backbone.setdefault(key, []).extend(a.idx for a in res.atoms if a.name in BACKBONE_NAMES)
        elif name in WATER_RESNAMES:
            o = [a.idx for a in res.atoms if a.element == 8 or a.name.upper().startswith("O")]
            if o:
                water_O.append(o[0]); water_res[o[0]] = res
                water_atoms[o[0]] = [a.idx for a in res.atoms]
        elif name in ION_RESNAMES:
            ions.extend(a.idx for a in res.atoms)
    sysd = _System(struct.coordinates / 10.0, box_nm, {k: np.array(v) for k, v in backbone.items()},
                   np.array(water_O, int), water_atoms, water_res, np.array(ions, int))
    return struct, sysd


def _select(sysd: _System, **kwargs) -> IntersheetSelection:
    return find_intersheet_waters(sysd.xyz, sysd.box, sysd.backbone, sysd.water_O, sysd.ions, **kwargs)


def _write_psf_pdb(struct, box_nm, psf_out, pdb_out):
    struct.box = [*(np.asarray(box_nm) * 10.0), 90.0, 90.0, 90.0]
    if psf_out is not None:
        struct.save(psf_out, overwrite=True)
    struct.save(pdb_out, overwrite=True, charmm=True)


# ---------------------------------------------------------------------------
# waters: delete
# ---------------------------------------------------------------------------
def remove_intersheet_waters_modeller(modeller, dry_run: bool = False, **kwargs) -> IntersheetSelection:
    """
    Delete inter-sheet waters from an OpenMM Modeller in place (call after
    addSolvent, before createSystem). kwargs go to find_intersheet_waters.
    With dry_run=True nothing is deleted; the selection is just returned.
    """
    sysd = _collect_modeller(modeller)
    sel = _select(sysd, **kwargs)
    logger.info(sel.summary())
    if not dry_run and sel.n_selected:
        modeller.delete([sysd.water_res[i] for i in sel.water_oxygen_idx])
    return sel


def remove_intersheet_waters_psf(psf_in: str, pdb_in: str, box_nm: Sequence[float] | None,
                                 psf_out: str, pdb_out: str, dry_run: bool = False,
                                 **kwargs) -> IntersheetSelection:
    """
    Remove inter-sheet waters from a PSF + PDB pair (e.g. VMD's assembly.psf /
    assembly.pdb) and write a new consistent pair. kwargs go to
    find_intersheet_waters. box_nm: (lx, ly, lz) in nm, e.g. from assembly.box;
    None uses the box in the PDB (CRYST1).
    """
    struct, sysd = _collect_psf(psf_in, pdb_in, box_nm)
    sel = _select(sysd, **kwargs)
    logger.info(sel.summary())
    if dry_run:
        return sel
    doomed = {id(sysd.water_res[i]) for i in sel.water_oxygen_idx}
    mask = [id(a.residue) in doomed for a in struct.atoms]
    n_before = len(struct.atoms)
    struct.strip(mask)
    _write_psf_pdb(struct, sysd.box, psf_out, pdb_out)
    logger.info(f"wrote {psf_out} and {pdb_out}: {n_before} -> {len(struct.atoms)} atoms")
    return sel


# ---------------------------------------------------------------------------
# ions: move out of the slab (swap places with a bulk water)
# ---------------------------------------------------------------------------
@dataclass
class IntersheetIonMove:
    """Result of remove_intersheet_ions_* (indices refer to the unchanged atom order)."""
    selection: IntersheetSelection
    moved_ion_idx: np.ndarray       # ions that were in the slab
    partner_water_O_idx: np.ndarray # bulk waters they swapped with (now in the slab)
    old_positions_nm: np.ndarray    # ion positions before the move
    new_positions_nm: np.ndarray    # ion positions after the move
    min_ion_ion_distance_nm: float  # closest distance from a moved ion to any other ion (min image)

    def summary(self) -> str:
        if not len(self.moved_ion_idx):
            return "no ions between the sheets; nothing moved"
        return (f"moved {len(self.moved_ion_idx)} ion(s) out of the inter-sheet slab by swapping with bulk "
                f"waters; nearest other ion to a moved ion: {self.min_ion_ion_distance_nm:.2f} nm. The partner "
                f"waters now sit in the slab (remove_intersheet_waters_* will take them out).")


def _plan_ion_moves(sysd: _System, sel: IntersheetSelection, min_ion_separation_nm: float):
    """Pick one bulk water per slab ion: farthest from the fibre axis, not in the slab,
    and at least `min_ion_separation_nm` from every other ion (old and new positions)."""
    xyz, box, f = sysd.xyz, sysd.box, sel.fibre_axis
    slab_ions = np.asarray(sel.ion_idx_in_slab, int)
    if not len(slab_ions):
        return slab_ions, np.zeros(0, int)

    in_slab_water = set(sel.water_oxygen_idx.tolist())
    cand = np.array([o for o in sysd.water_O if o not in in_slab_water], int)
    d = _min_image(xyz[cand] - sel.centre, box)
    radial = np.linalg.norm(d - np.outer(d @ f, f), axis=1)
    order = cand[np.argsort(-radial)]                        # most "bulk" first

    other_ions = [i for i in sysd.ions if i not in set(slab_ions.tolist())]
    occupied = [xyz[i] for i in other_ions]                  # ions that stay put
    partners = []
    for _ion in slab_ions:
        for o in order:
            if o in partners:
                continue
            if occupied:
                dist = np.linalg.norm(_min_image(np.array(occupied) - xyz[o], box), axis=1)
                if dist.min() < min_ion_separation_nm:
                    continue
            partners.append(o)
            occupied.append(xyz[o])
            break
        else:
            raise RuntimeError(f"no bulk water is at least {min_ion_separation_nm} nm from every ion; "
                               f"lower min_ion_separation_nm")
    return slab_ions, np.array(partners, int)


def _apply_swaps(xyz: np.ndarray, sysd: _System, ions: np.ndarray, partners: np.ndarray) -> np.ndarray:
    """Ion -> partner water's O site; whole water translated rigidly so its O sits at the ion's old site."""
    new = xyz.copy()
    for ion, o in zip(ions, partners):
        ion_old, o_old = xyz[ion].copy(), xyz[o].copy()
        shift = ion_old - o_old
        for a in sysd.water_atoms[o]:
            new[a] = xyz[a] + shift
        new[ion] = o_old
    return new


def _nearest_other_ion(xyz: np.ndarray, all_ions: np.ndarray, moved: np.ndarray, box) -> float:
    if len(moved) == 0 or len(all_ions) < 2:
        return float("inf")
    best = float("inf")
    for i in moved:
        others = all_ions[all_ions != i]
        best = min(best, float(np.linalg.norm(_min_image(xyz[others] - xyz[i], box), axis=1).min()))
    return best


def _move_ions(sysd: _System, min_ion_separation_nm: float, **kwargs):
    kwargs.setdefault("warn_cavity", False)
    sel = _select(sysd, **kwargs)
    ions, partners = _plan_ion_moves(sysd, sel, min_ion_separation_nm)
    new_xyz = _apply_swaps(sysd.xyz, sysd, ions, partners)
    result = IntersheetIonMove(sel, ions, partners, sysd.xyz[ions].copy(), new_xyz[ions].copy(),
                               _nearest_other_ion(new_xyz, sysd.ions, ions, sysd.box))
    return result, new_xyz


def remove_intersheet_ions_modeller(modeller, dry_run: bool = False, min_ion_separation_nm: float = 0.6,
                                    **kwargs) -> IntersheetIonMove:
    """
    Move every ion that sits between the sheets out into bulk solvent, in place.

    Each slab ion swaps places with a bulk water (the one farthest from the fibre
    axis that is >= min_ion_separation_nm from every other ion): the ion goes to the
    water's oxygen site and the whole water is translated into the ion's old spot.
    No atoms are added or deleted, so charge, salt concentration and atom order are
    unchanged. Call it before remove_intersheet_waters_modeller so the displaced
    waters are removed too. kwargs go to find_intersheet_waters.
    """
    from openmm import Vec3
    from openmm.unit import nanometer
    sysd = _collect_modeller(modeller)
    result, new_xyz = _move_ions(sysd, min_ion_separation_nm, **kwargs)
    logger.info(result.summary())
    if not dry_run and len(result.moved_ion_idx):
        modeller.positions = [Vec3(*map(float, p)) for p in new_xyz] * nanometer
    return result


def remove_intersheet_ions_psf(psf_in: str, pdb_in: str, box_nm: Sequence[float] | None,
                               pdb_out: str, dry_run: bool = False, min_ion_separation_nm: float = 0.6,
                               **kwargs) -> IntersheetIonMove:
    """
    Same as remove_intersheet_ions_modeller for a PSF + PDB pair. Only coordinates
    change, so the PSF is untouched and only a new PDB (pdb_out) is written; keep
    using psf_in with it. Chain it before remove_intersheet_waters_psf:

        remove_intersheet_ions_psf("assembly.psf", "assembly.pdb", box, "assembly_ionsout.pdb")
        remove_intersheet_waters_psf("assembly.psf", "assembly_ionsout.pdb", box,
                                     "assembly_dry.psf", "assembly_dry.pdb")
    """
    struct, sysd = _collect_psf(psf_in, pdb_in, box_nm)
    result, new_xyz = _move_ions(sysd, min_ion_separation_nm, **kwargs)
    logger.info(result.summary())
    if not dry_run:
        struct.coordinates = new_xyz * 10.0   # nm -> A
        _write_psf_pdb(struct, sysd.box, None, pdb_out)
        logger.info(f"wrote {pdb_out} (topology unchanged: keep using {psf_in})")
    return result