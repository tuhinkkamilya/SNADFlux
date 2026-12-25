# SNADFlux

Process-based model of simultaneous nitrification, anammox and denitrification
(SNAD) in stormwater biofilters, with the water-quantity model that generates
its hydraulic input.

Supporting code for:
Kamilya et al., *Journal of Environmental Chemical Engineering* (manuscript
JECE-D-26-23319).

## Contents

| File | Description |
|---|---|
| `SNADFLUX_UNSW_DATA.py` | SNADFlux applied to the UNSW laboratory columns |
| `SNADFLUX_QUT_DATA.py` | SNADFlux applied to the QUT laboratory columns |
| `MPiRe_UNSW.py` | Water-quantity model, UNSW column configuration (32 mm diameter) |
| `MPiRe_QUT.py` | Water-quantity model, QUT column configuration (40 mm diameter) |

## How to run

Run the relevant `MPiRe_*.py` script first. It writes `MPiRe_output_lab.xlsx`
into its own directory, which the matching SNADFlux script then reads together
with the experimental data file for the antecedent dry period being simulated
(`experimental_data1_Anammox_24.csv`, `_48.csv`, `_72.csv`).

Each SNADFlux script expects its input files in the same directory as itself.

## Numerical settings

The ordinary differential equations are integrated with SciPy `solve_ivp` using
stiff implicit methods. Calibration runs use BDF with relative and absolute
tolerances of 1e-6 and 1e-8; forward simulations use 1e-5 and 1e-7. If a stiff
step fails to converge the solver falls back through LSODA, Radau and BDF in
turn. Nitrogen conservation is verified separately on a closed system at
tolerances of 1e-9 and 1e-11. Dry and wet cycling is repeated until zone
concentrations at the start of successive wet phases differ by less than 5%.

## Requirements

Python 3.10 or later, with numpy, scipy, pandas, matplotlib, openpyxl, tqdm,
rich and SALib. CuPy is used for GPU acceleration if present and is optional.

## Data availability

The experimental data are not included in this repository.

The UNSW column dataset is described in Tang et al., *Environmental Science &
Technology* (https://doi.org/10.1021/acs.est.5c11117) and Tang et al., *Water
Research* (https://doi.org/10.1016/j.watres.2026.127054), and is available from
the authors of those studies on request, consistent with the data availability
statements of those publications.

The QUT column dataset is from a companion experimental study that has not yet
been published. It will be released with that publication, and is available
from the corresponding author on request in the meantime.
