"""Response of the HE science detectors in the spectral bins of the background model.

Follows ``herspgen`` of HXMTSOFT: the response of a detector is its redistribution matrix
times its effective area (CALDB entries RMF<n> and ARF<n>, the latest valid file), and the
response of a spectrum summed over detectors is the sum. ``herspgen`` also multiplies each
detector by the transmission of its collimator for the pointing of the observation (CALDB
HEPSF); that factor does not depend on energy and is left to the normalisation of the
source here (``transmission`` takes it when it is known).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neubach.data import dataset as D


def _latest(index, name: str) -> str:
    """File of the CALDB entry ``name`` with the latest start of validity."""
    rows = [r for r in index if str(r["CAL_CNAM"]).strip() == name and int(r["CAL_QUAL"]) == 0]
    if not rows:
        raise FileNotFoundError(f"no CALDB entry {name}")
    return str(max(rows, key=lambda r: (str(r["CAL_VSD"]), str(r["CAL_VST"])))["CAL_FILE"]).strip()


def detector_response(caldb_he: Path, det: int) -> tuple[np.ndarray, np.ndarray]:
    """Energy edges [n + 1] (keV) and response [energy, PI channel] (cm2) of one detector."""
    from astropy.io import fits

    caldb_he = Path(caldb_he)
    with fits.open(caldb_he / "caldb.indx") as f:
        rmf, arf = _latest(f[1].data, f"RMF{det}"), _latest(f[1].data, f"ARF{det}")
    with fits.open(caldb_he / rmf) as f:
        m = f["MATRIX"].data
        if not ((m["N_GRP"] == 1).all() and (m["F_CHAN"] == 0).all() and (m["N_CHAN"] == m["MATRIX"].shape[1]).all()):
            raise ValueError(f"{rmf}: the matrix is not stored in full")
        matrix = np.asarray(m["MATRIX"], float)
        edges = np.append(np.asarray(m["ENERG_LO"], float), float(m["ENERG_HI"][-1]))
    with fits.open(caldb_he / arf) as f:
        a = f["SPECRESP"].data
        if not np.allclose(a["ENERG_LO"], edges[:-1]):
            raise ValueError(f"{arf}: energy grid differs from {rmf}")
        area = np.asarray(a["SPECRESP"], float)
    return edges, matrix * area[:, None]


def summed_response(caldb_he: Path, detectors=D.SCIENCE_DET, transmission=None, pi_edges=D.SPEC_EDGES) -> tuple[np.ndarray, np.ndarray]:
    """Energy edges (keV) and response [energy, bin] (cm2) of the spectrum summed over ``detectors``,
    in the bins of PI channels ``pi_edges``. ``transmission``: factor of every detector (default 1)."""
    total, edges = None, None
    for k, det in enumerate(detectors):
        edges, r = detector_response(caldb_he, int(det))
        r = r if transmission is None else r * float(transmission[k])
        total = r if total is None else total + r
    cum = np.concatenate([np.zeros((len(total), 1)), np.cumsum(total, axis=1)], axis=1)
    return edges, cum[:, np.asarray(pi_edges)[1:]] - cum[:, np.asarray(pi_edges)[:-1]]


def powerlaw(edges: np.ndarray, norm: float, index: float) -> np.ndarray:
    """Photons / cm2 / s in every energy bin of ``norm * E^-index`` (photons / cm2 / s / keV at 1 keV)."""
    if abs(index - 1.0) < 1e-9:
        return norm * np.diff(np.log(edges))
    return norm * np.diff(edges ** (1.0 - index)) / (1.0 - index)


def write_rsp(path: Path, edges: np.ndarray, response: np.ndarray, pi_edges=D.SPEC_EDGES) -> None:
    """OGIP response file for the binned spectrum: one channel per bin of the model."""
    from astropy.io import fits

    n_e, n_ch = response.shape
    kev = D.pi_to_kev(np.asarray(pi_edges))
    matrix = fits.BinTableHDU.from_columns([
        fits.Column("ENERG_LO", "E", "keV", array=edges[:-1]), fits.Column("ENERG_HI", "E", "keV", array=edges[1:]),
        fits.Column("N_GRP", "I", array=np.ones(n_e, int)), fits.Column("F_CHAN", "I", array=np.zeros(n_e, int)),
        fits.Column("N_CHAN", "I", array=np.full(n_e, n_ch)), fits.Column("MATRIX", f"{n_ch}E", "cm**2", array=response)], name="MATRIX")
    bounds = fits.BinTableHDU.from_columns([
        fits.Column("CHANNEL", "I", array=np.arange(n_ch)), fits.Column("E_MIN", "E", "keV", array=kev[:-1]),
        fits.Column("E_MAX", "E", "keV", array=kev[1:])], name="EBOUNDS")
    for h, cls in ((matrix, "RSP_MATRIX"), (bounds, "EBOUNDS")):
        h.header.update({"TELESCOP": "HXMT", "INSTRUME": "HE", "FILTER": "NONE", "CHANTYPE": "PI", "DETCHANS": n_ch,
                         "HDUCLASS": "OGIP", "HDUCLAS1": "RESPONSE", "HDUCLAS2": cls, "HDUVERS": "1.3.0"})
    matrix.header["TLMIN4"] = 0
    matrix.header["HDUCLAS3"] = "FULL"
    fits.HDUList([fits.PrimaryHDU(), matrix, bounds]).writeto(path, overwrite=True)
