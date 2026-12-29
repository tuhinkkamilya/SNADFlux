
import os
import sys

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import truncnorm, lognorm, gaussian_kde
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Calibri', 'Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 12,
    'font.weight': 'bold',          # All text bold by default

    'xtick.labelsize': 13,
    'ytick.labelsize': 13,

    'axes.labelsize': 14,
    'axes.labelweight': 'bold',

    'axes.titlesize': 14,
    'axes.titleweight': 'bold',

    'legend.fontsize': 11,
    'legend.title_fontsize': 12,

    'figure.titlesize': 16,
    'figure.titleweight': 'bold',

    'mathtext.default': 'regular',
})

matplotlib.rcParams['xtick.major.size'] = 6
matplotlib.rcParams['ytick.major.size'] = 6
matplotlib.rcParams['xtick.major.width'] = 1.2
matplotlib.rcParams['ytick.major.width'] = 1.2
matplotlib.rcParams['axes.linewidth'] = 1.2

def apply_bold_ticks(fig):
    for ax in fig.get_axes():
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontfamily('sans-serif')
from datetime import datetime
import time
import warnings
os.environ['NUMBA_LLVM_PASS_TIMINGS'] = '0'
os.environ['NUMBA_OPT'] = '2'
try:
    import numba
except Exception:
    import types
    numba = types.ModuleType('numba')
    def _njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f
    numba.njit = _njit
    print("[Warning] numba unavailable — ODE functions will run without JIT (slower)")
from tqdm import tqdm

warnings.filterwarnings('ignore', message='invalid value encountered', category=RuntimeWarning)

ANAMMOX_DATASET_CONFIG = {
    'name': 'Anammox Lab Experiment - Yinghui (48hr HRT)',
    'exp_file': 'experimental_data1_Anammox_48.csv',
    'flow_file': 'MPiRe_output_lab.xlsx',
    'inflow': {
        'Org_N': 0.0,
        'NH4_N': 33,
        'NO2_N': 0.00315,
        'NO3_N': 0.36,
        'COD': 65.0,
        'O2': 8.0
    },
    'cod_after_unsaturated': 15.0,
    'cod_after_saturated': 8.0,
    'do_after_unsaturated': 5.5,
    'do_after_saturated': 1.5,
    'dry_duration': 48.0,
    'category': 'anammox'
}

ANAMMOX_DATASET_CONFIG_24 = {
    'name': 'Anammox Lab Experiment - Yinghui (24hr HRT)',
    'exp_file': 'experimental_data1_Anammox_24.csv',
    'flow_file': 'MPiRe_output_lab.xlsx',   # Same flow file
    'inflow': {
        'Org_N': 0.0,
        'NH4_N': 33,
        'NO2_N': 0.00315,
        'NO3_N': 0.36,
        'COD': 65.0,
        'O2': 8.0
    },
    'cod_after_unsaturated': 15.0,
    'cod_after_saturated': 8.0,
    'do_after_unsaturated': 5.5,
    'do_after_saturated': 1.5,
    'dry_duration': 24.0,
    'category': 'anammox'
}

ANAMMOX_DATASET_CONFIG_72 = {
    'name': 'Anammox Lab Experiment - Yinghui (72hr HRT)',
    'exp_file': 'experimental_data1_Anammox_72.csv',
    'flow_file': 'MPiRe_output_lab.xlsx',
    'inflow': {
        'Org_N': 0.0,
        'NH4_N': 33,
        'NO2_N': 0.00315,
        'NO3_N': 0.36,
        'COD': 65.0,
        'O2': 8.0
    },
    'cod_after_unsaturated': 15.0,
    'cod_after_saturated': 8.0,
    'do_after_unsaturated': 5.5,
    'do_after_saturated': 1.5,
    'dry_duration': 72.0,
    'category': 'anammox'
}

ALL_DATASET_CONFIGS = [ANAMMOX_DATASET_CONFIG, ANAMMOX_DATASET_CONFIG_24]

NH4_YLIM = {
    'unsaturated': 35.0,   # USZ: inflow is 33 mg/L → cap at 35
    'saturated': 20.0,     # SZ: cap at 20
}
NH4_YLIM_USZ = NH4_YLIM['unsaturated']
NH4_YLIM_SZ = NH4_YLIM['saturated']

LITERATURE_RATES = {
    'k_nit1': {
        'range': (0.1, 2.4), 'typical': 1.0, 'unit': '1/day',
        'source': 'Henze et al., 2000 / ASM-family scale; extended as apparent biofilm rate',
        'notes': 'Use as apparent nitritation rate, not pure AOB growth rate.'
    },
    'k_nit2': {
        'range': (1.0, 2.4), 'typical': 5.0, 'unit': '1/day',
        'source': 'ASM-family scale, widened for apparent NOB/biofilm nitrite oxidation capacity',
        'notes': 'Upper end is empirical/apparent; avoid describing 15/day as intrinsic NOB growth.'
    },
    'k_den1': {
        'range': (0.05, 5.0), 'typical': 1.5, 'unit': '1/day',
        'source': 'Igielski et al., 2019 bioretention IWSZ ~1.6/day; CW2D anoxic heterotroph scale ~5/day',
        'notes': 'NO3 -> NO2 denitrification step; apparent bulk/biofilm rate.'
    },
    'k_den2': {
        'range': (0.05, 5.0), 'typical': 1.5, 'unit': '1/day',
        'source': 'Igielski et al., 2019 bioretention IWSZ ~1.6/day; CW2D anoxic heterotroph scale ~5/day',
        'notes': 'NO2 -> N2 denitrification step; apparent bulk/biofilm rate.'
    },
    'k_anammox': {
        'range': (0.05, 1.5), 'typical': 1.0, 'unit': 'mg-N/L/day equivalent',
        'source': 'Strous et al., 1998 stoichiometry and slow anammox growth; passive/VBS studies support occurrence in saturated biofilm zones',
        'notes': 'Not an intrinsic d^-1 growth constant in this code form; interpret as apparent maximum volumetric capacity. Upper end is empirical and should be reported as calibrated capacity.'
    }
}

ANAMMOX_O2_INHIBITION_SENSITIVITY_VALUES = (0.05, 0.10, 0.20, 0.50)  # mg O2/L

def _safe_input(prompt: str, default: str) -> str:
    try:
        s = input(prompt)
        return s if s.strip() != "" else default
    except EOFError:
        print(f"[Info] Using default '{default}'")
        return default

CALIBRATION_HRTS = (24.0, 48.0)

def _is_extrapolated_hrt(h, calibration_hrts=CALIBRATION_HRTS, tol=0.5):
    return not any(abs(float(h) - c) < tol for c in calibration_hrts)

def _calibration_hrts_from(sweep_results=None):
    if sweep_results:
        hrts = sweep_results.get('mass_balance_hrts') or []
        if len(hrts):
            return tuple(float(h) for h in hrts)
    return CALIBRATION_HRTS

def _hrt_tick_labels(hrts, calibration_hrts=CALIBRATION_HRTS, tol=0.5):
    labels = []
    for h in hrts:
        h = float(h)
        observed = any(abs(h - c) < tol for c in calibration_hrts)
        labels.append(f'{int(round(h))}h' if observed
                      else f'{int(round(h))}h\n(extrap.)')
    return labels

def zone_water_volumes_L(sweep_results, hrt):
    zv = (sweep_results or {}).get('zone_water_volumes_mL') or {}
    entry = zv.get(float(hrt)) or zv.get(hrt) or {}
    V_usz_mL = float(entry.get('V_usz_mean_mL', 50000.0))
    V_sz_mL = float(entry.get('V_sz_mean_mL', 100000.0))
    return V_usz_mL / 1000.0, V_sz_mL / 1000.0

def verify_nitrogen_closure(model=None, duration_h=48.0, verbose=True):
    if model is not None:
        T = model.T
        k_usz = model._build_k_arr_usz(1.0, 2.5, 0.5, 0.5, 0.8)
        k_sz = model._build_k_arr_sz(1.0, 2.5, 0.5, 0.5, 0.8)
        kin = (model.KCODden, model.KIden, model.KOnit, model.KI_anammox,
               model.K_NH4_anammox, model.K_NO2_anammox)
        o2sat = model.O2_sat_conc
        kla_u, kla_s = model.k_La_unsaturated, model.k_La_saturated
        ws_u = model.water_saturation['unsaturated']
        ws_s = model.water_saturation['saturated']
        th_s, dfac = model.theta_s, model.depth_factor
        delay_s = model.sz_o2_decay_delay_h * 3600.0
        tau_s = model.sz_o2_decay_tau_h * 3600.0
        hill_n = getattr(model, 'anammox_o2_hill_n', 1.0)
        ko_aob = getattr(model, 'KO_AOB', model.KOnit)
        ko_nob = getattr(model, 'KO_NOB', model.KOnit)
        o2_0 = model.sz_batch_initial_o2
    else:
        base = np.array([1.0, 2.5, 0.5, 0.5, 0.8, 0.30]) / 86400.0
        k_usz = k_sz = base
        kin = (30.0, 0.6, 0.2, 0.5, 0.3, 0.03)
        o2sat, kla_u, kla_s = 8.4, 5.0, 3.0
        ws_u, ws_s, th_s, dfac = 0.4, 1.0, 0.45, 0.8
        delay_s = tau_s = 24.0 * 3600.0
        hill_n = 1.0
        ko_aob = ko_nob = 0.2
        o2_0 = 5.5

    y0 = np.array([10.0, 0.0, 12.0, 0.05, 8.0, 0.0, o2_0] * 2, dtype=np.float64)

    def rhs(t, y):
        return anammox_ode_dry_phase(t, y, k_usz, k_sz, ws_u, ws_s, *kin,
                                     o2sat, kla_u, kla_s, th_s, dfac,
                                     delay_s, tau_s, hill_n, ko_aob, ko_nob)

    sol = solve_ivp(rhs, (0.0, duration_h * 3600.0), y0,
                    method='BDF', rtol=1e-9, atol=1e-11)
    if not sol.success:
        if verbose:
            print("verify_nitrogen_closure: integration failed")
        return None

    out = {}
    for zone, off in (('USZ', 0), ('SZ', 7)):
        n0 = float(y0[off + 2] + y0[off + 3] + y0[off + 4] + y0[off + 5])
        n1 = float(sol.y[off + 2, -1] + sol.y[off + 3, -1] +
                   sol.y[off + 4, -1] + sol.y[off + 5, -1])
        out[zone] = {
            'N_initial_mgN_per_L': n0,
            'N_final_mgN_per_L': n1,
            'residual_mgN_per_L': n1 - n0,
            'residual_pct': 100.0 * (n1 - n0) / n0 if n0 > 0 else float('nan'),
            'N2_final_mgN_per_L': float(sol.y[off + 5, -1]),
        }

    if verbose:
        print("\n" + "=" * 72)
        print(f"NITROGEN CLOSURE CHECK — dry phase, {duration_h:.0f} h")
        print("=" * 72)
        for zone, d in out.items():
            print(f"  {zone}:  N in = {d['N_initial_mgN_per_L']:7.4f}   "
                  f"N out = {d['N_final_mgN_per_L']:7.4f}   "
                  f"residual = {d['residual_mgN_per_L']:+.4f} mg N/L "
                  f"({d['residual_pct']:+.3f} %)   "
                  f"N2 = {d['N2_final_mgN_per_L']:.4f}")
        print("  Small positive residual = N released from the sorbed NH4 pool.")
        print("  A negative residual of several percent means the anammox")
        print("  stoichiometry has regressed (check y_N2_anammox = 2.04).")
        print("=" * 72 + "\n")
    return out

@numba.njit(cache=True)
def anammox_ode_dry_phase(
        t, y_arr, k_arr_usz, k_arr_sz,
        water_sat_usz, water_sat_sz,
        KCODden, KIden, KOnit, KI_anammox, K_NH4_anammox, K_NO2_anammox,
        O2_sat_conc, k_La_usz, k_La_sz,
        theta_s, depth_factor):
    num_sp = 7
    dydt = np.zeros_like(y_arr)
    eps = 1e-10

    y_O2_NH4N = 3.43
    y_O2_NO2N = 1.14
    COD_per_NO3_to_NO2 = 1.14
    COD_per_NO2_to_N2 = 1.72
    y_NH4_anammox = 1.0
    y_NO2_anammox = 1.32
    y_NO3_anammox = 0.26
    y_N2_anammox = 2.04

    kads_L_per_mg = 0.0005
    Smax_mg_per_g = 0.005          # 5 ug/g, unchanged in magnitude
    rho_b_g_per_L = 1500.0         # dry bulk density of filter media, g/L
    K_O2_COD = 0.5

    C_usz = y_arr[0:num_sp].copy()
    k_nit1_usz, k_nit2_usz, k_den1_usz, k_den2_usz, k_anammox_usz, k_cod_aero_usz = k_arr_usz

    C_COD_usz = max(0.0, C_usz[0])
    C_NH4_N_usz = max(0.0, C_usz[2])
    C_NO2_N_usz = max(0.0, C_usz[3])
    C_NO3_N_usz = max(0.0, C_usz[4])
    C_O2_usz = max(0.0, C_usz[6])

    f_O2_inhib_usz = KIden / (KIden + C_O2_usz + eps)
    f_O2_lim_usz = C_O2_usz / (KOnit + C_O2_usz + eps)
    f_C_den_usz = C_COD_usz / (KCODden + C_COD_usz + eps)

    r_nit1_usz = k_nit1_usz * C_NH4_N_usz * f_O2_lim_usz
    r_nit2_usz = k_nit2_usz * C_NO2_N_usz * f_O2_lim_usz
    r_den1_usz = k_den1_usz * C_NO3_N_usz * f_O2_inhib_usz * f_C_den_usz
    r_den2_usz = k_den2_usz * C_NO2_N_usz * f_O2_inhib_usz * f_C_den_usz

    f_O2_inhib_anammox_usz = KI_anammox / (KI_anammox + C_O2_usz + eps)
    f_NH4_anammox_usz = C_NH4_N_usz / (K_NH4_anammox + C_NH4_N_usz + eps)
    f_NO2_anammox_usz = C_NO2_N_usz / (K_NO2_anammox + C_NO2_N_usz + eps)
    r_anammox_usz = k_anammox_usz * f_NH4_anammox_usz * f_NO2_anammox_usz * f_O2_inhib_anammox_usz

    f_O2_aer_usz = C_O2_usz / (K_O2_COD + C_O2_usz + eps)
    r_cod_aer_usz = k_cod_aero_usz * C_COD_usz * f_O2_aer_usz
    oxygen_xfer_usz = k_La_usz * (O2_sat_conc - C_O2_usz) / 86400.0

    denom_usz = 1.0 + kads_L_per_mg * C_NH4_N_usz
    theta_w_usz = max(theta_s * water_sat_usz, 1e-6)
    dSeq_dC_usz = (kads_L_per_mg * Smax_mg_per_g) / (denom_usz * denom_usz)
    retardation_factor_usz = 1.0 + (rho_b_g_per_L / theta_w_usz) * dSeq_dC_usz

    dC_NH4_bio_usz = -r_nit1_usz - r_anammox_usz * y_NH4_anammox

    dydt[0] = -(COD_per_NO3_to_NO2 * r_den1_usz + COD_per_NO2_to_N2 * r_den2_usz) - r_cod_aer_usz
    dydt[1] = 0.0
    dydt[2] = dC_NH4_bio_usz / retardation_factor_usz
    dydt[3] = r_nit1_usz - r_nit2_usz + r_den1_usz - r_den2_usz - r_anammox_usz * y_NO2_anammox
    dydt[4] = r_nit2_usz - r_den1_usz + r_anammox_usz * y_NO3_anammox
    dydt[5] = r_den2_usz + r_anammox_usz * y_N2_anammox
    dydt[6] = -(y_O2_NH4N * r_nit1_usz + y_O2_NO2N * r_nit2_usz) - r_cod_aer_usz + oxygen_xfer_usz

    C_sz = y_arr[num_sp:2*num_sp].copy()
    k_nit1_sz, k_nit2_sz, k_den1_sz, k_den2_sz, k_anammox_sz, k_cod_aero_sz = k_arr_sz

    C_COD_sz = max(0.0, C_sz[0])
    C_NH4_N_sz = max(0.0, C_sz[2])
    C_NO2_N_sz = max(0.0, C_sz[3])
    C_NO3_N_sz = max(0.0, C_sz[4])
    C_O2_sz = max(0.0, C_sz[6])

    f_O2_inhib_sz = KIden / (KIden + C_O2_sz + eps)
    f_O2_lim_sz = C_O2_sz / (KOnit + C_O2_sz + eps)
    f_C_den_sz = C_COD_sz / (KCODden + C_COD_sz + eps)

    r_nit1_sz = k_nit1_sz * C_NH4_N_sz * f_O2_lim_sz
    r_nit2_sz = k_nit2_sz * C_NO2_N_sz * f_O2_lim_sz
    r_den1_sz = k_den1_sz * C_NO3_N_sz * f_O2_inhib_sz * f_C_den_sz
    r_den2_sz = k_den2_sz * C_NO2_N_sz * f_O2_inhib_sz * f_C_den_sz

    f_O2_inhib_anammox_sz = KI_anammox / (KI_anammox + C_O2_sz + eps)
    f_NH4_anammox_sz = C_NH4_N_sz / (K_NH4_anammox + C_NH4_N_sz + eps)
    f_NO2_anammox_sz = C_NO2_N_sz / (K_NO2_anammox + C_NO2_N_sz + eps)
    r_anammox_sz = k_anammox_sz * f_NH4_anammox_sz * f_NO2_anammox_sz * f_O2_inhib_anammox_sz

    f_O2_aer_sz = C_O2_sz / (K_O2_COD + C_O2_sz + eps)
    r_cod_aer_sz = k_cod_aero_sz * C_COD_sz * f_O2_aer_sz
    t_delay_sz = 12.0 * 3600.0
    if t < t_delay_sz:
        decay_sz = 1.0
    else:
        decay_sz = np.exp(-(t - t_delay_sz) / (12.0 * 3600.0))
    oxygen_xfer_sz = k_La_sz * decay_sz * (O2_sat_conc - C_O2_sz) / 86400.0

    denom_sz = 1.0 + kads_L_per_mg * C_NH4_N_sz
    theta_w_sz = max(theta_s * water_sat_sz, 1e-6)
    dSeq_dC_sz = (kads_L_per_mg * Smax_mg_per_g) / (denom_sz * denom_sz)
    retardation_factor_sz = 1.0 + (rho_b_g_per_L / theta_w_sz) * dSeq_dC_sz

    dC_NH4_bio_sz = -r_nit1_sz - r_anammox_sz * y_NH4_anammox

    cod_hydrolysis_sz = 2.0 / 86400.0  # mg/L/day → mg/L/s

    dydt[num_sp + 0] = cod_hydrolysis_sz - (COD_per_NO3_to_NO2 * r_den1_sz + COD_per_NO2_to_N2 * r_den2_sz) - r_cod_aer_sz
    dydt[num_sp + 1] = 0.0
    dydt[num_sp + 2] = dC_NH4_bio_sz / retardation_factor_sz
    dydt[num_sp + 3] = r_nit1_sz - r_nit2_sz + r_den1_sz - r_den2_sz - r_anammox_sz * y_NO2_anammox
    dydt[num_sp + 4] = r_nit2_sz - r_den1_sz + r_anammox_sz * y_NO3_anammox
    dydt[num_sp + 5] = r_den2_sz + r_anammox_sz * y_N2_anammox
    dydt[num_sp + 6] = -(y_O2_NH4N * r_nit1_sz + y_O2_NO2N * r_nit2_sz) - r_cod_aer_sz + oxygen_xfer_sz

    return dydt

@numba.njit(cache=True)
def sz_only_ode_wet_phase(t, y_arr, k_arr_sz,
                          KCODden, KIden, KOnit,
                          KI_anammox, K_NH4_anammox, K_NO2_anammox,
                          O2_sat_conc, k_La_sz,
                          C_in, Q_fs, V_sz, N_tanks,
                          theta_s, water_sat_sz,
                          anammox_o2_hill_n, KO_AOB, KO_NOB):
    num_sp = 7
    dydt = np.zeros_like(y_arr)
    eps = 1e-10

    y_O2_NH4N = 3.43
    y_O2_NO2N = 1.14
    COD_per_NO3_to_NO2 = 1.14
    COD_per_NO2_to_N2 = 1.72
    y_NH4_anammox = 1.0
    y_NO2_anammox = 1.32
    y_NO3_anammox = 0.26
    y_N2_anammox = 2.04

    kads_L_per_mg = 0.0005        # Langmuir affinity constant, L/mg
    Smax_mg_per_g = 0.005         # sorption capacity, 5 ug/g -> mg/g
    rho_b_g_per_L = 1500.0        # dry bulk density of filter media, g/L
    K_O2_COD = 0.5

    k_nit1_sz_r, k_nit2_sz_r, k_den1_sz_r, k_den2_sz_r, k_anammox_sz_r, k_cod_aero_sz_r = k_arr_sz

    V_tank = V_sz / N_tanks
    turnover_rate = Q_fs / max(V_tank, 1e-9)

    for i in range(N_tanks):
        if i == 0:
            Cin = C_in
        else:
            prev_start = (i - 1) * num_sp
            Cin = y_arr[prev_start:prev_start + num_sp].copy()

        start = i * num_sp
        C_tank = y_arr[start:start + num_sp].copy()
        transport_tank = turnover_rate * (Cin - C_tank)

        C_COD_sz = max(0.0, C_tank[0])
        C_NH4_N_sz = max(0.0, C_tank[2])
        C_NO2_N_sz = max(0.0, C_tank[3])
        C_NO3_N_sz = max(0.0, C_tank[4])
        C_O2_sz = max(0.0, C_tank[6])

        f_O2_inhib_sz = KIden / (KIden + C_O2_sz + eps)
        f_O2_AOB_sz = C_O2_sz / (KO_AOB + C_O2_sz + eps)
        f_O2_NOB_sz = C_O2_sz / (KO_NOB + C_O2_sz + eps)
        f_C_den_sz = C_COD_sz / (KCODden + C_COD_sz + eps)

        r_nit1_sz = k_nit1_sz_r * C_NH4_N_sz * f_O2_AOB_sz
        r_nit2_sz = k_nit2_sz_r * C_NO2_N_sz * f_O2_NOB_sz
        r_den1_sz = k_den1_sz_r * C_NO3_N_sz * f_O2_inhib_sz * f_C_den_sz
        r_den2_sz = k_den2_sz_r * C_NO2_N_sz * f_O2_inhib_sz * f_C_den_sz

        _KIn_sz = KI_anammox ** anammox_o2_hill_n
        f_O2_inhib_anammox_sz = _KIn_sz / (_KIn_sz + C_O2_sz ** anammox_o2_hill_n + eps)
        f_NH4_anammox_sz = C_NH4_N_sz / (K_NH4_anammox + C_NH4_N_sz + eps)
        f_NO2_anammox_sz = C_NO2_N_sz / (K_NO2_anammox + C_NO2_N_sz + eps)
        r_anammox_sz = k_anammox_sz_r * f_NH4_anammox_sz * f_NO2_anammox_sz * f_O2_inhib_anammox_sz

        f_O2_aer_sz = C_O2_sz / (K_O2_COD + C_O2_sz + eps)
        r_cod_aer_sz = k_cod_aero_sz_r * C_COD_sz * f_O2_aer_sz

        KLA_FLOW_SZ = 2.5e-3       # d^-1 per (mL/s)
        k_La_dynamic_sz = k_La_sz + KLA_FLOW_SZ * Q_fs
        oxygen_xfer_sz = k_La_dynamic_sz * (O2_sat_conc - C_O2_sz) / 86400.0

        theta_w_sz = max(theta_s * water_sat_sz, 1e-6)
        denom_sz = 1.0 + kads_L_per_mg * C_NH4_N_sz
        dSeq_dC_sz = (kads_L_per_mg * Smax_mg_per_g) / (denom_sz * denom_sz)
        retardation_factor_sz = 1.0 + (rho_b_g_per_L / theta_w_sz) * dSeq_dC_sz

        dC_NH4_bio_sz = -r_nit1_sz - r_anammox_sz * y_NH4_anammox

        R_sz = np.zeros(num_sp)
        R_sz[0] = -(COD_per_NO3_to_NO2 * r_den1_sz + COD_per_NO2_to_N2 * r_den2_sz) - r_cod_aer_sz
        R_sz[1] = 0.0
        R_sz[2] = dC_NH4_bio_sz / retardation_factor_sz
        R_sz[3] = r_nit1_sz - r_nit2_sz + r_den1_sz - r_den2_sz - r_anammox_sz * y_NO2_anammox
        R_sz[4] = r_nit2_sz - r_den1_sz + r_anammox_sz * y_NO3_anammox
        R_sz[5] = r_den2_sz + r_anammox_sz * y_N2_anammox
        R_sz[6] = -(y_O2_NH4N * r_nit1_sz + y_O2_NO2N * r_nit2_sz) - r_cod_aer_sz + oxygen_xfer_sz

        dydt[start:start + num_sp] = transport_tank + R_sz

    return dydt

@numba.njit(cache=True)
def anammox_ode_wet_phase_tanks_in_series(
        t, y_arr,
        k_arr_usz, k_arr_sz,
        water_sat,
        KCODden, KIden, KOnit, KI_anammox, K_NH4_anammox, K_NO2_anammox,
        O2_sat_conc, k_La_usz, k_La_sz,
        theta_s, depth_factor,
        inflow_concs, Q_in, Q_pf, Q_fs, Q_pipe,
        V_pond, V_usz, V_sz, N_tanks):
    num_sp = 7
    dydt = np.zeros_like(y_arr)
    eps = 1e-10

    y_O2_NH4N = 3.43
    y_O2_NO2N = 1.14
    COD_per_NO3_to_NO2 = 1.14
    COD_per_NO2_to_N2 = 1.72
    y_NH4_anammox = 1.0
    y_NO2_anammox = 1.32
    y_NO3_anammox = 0.26
    y_N2_anammox = 2.04

    kads_L_per_mg = 0.0005
    Smax_mg_per_g = 0.005          # 5 ug/g, unchanged in magnitude
    rho_b_g_per_L = 1500.0         # dry bulk density of filter media, g/L
    K_O2_COD = 0.5

    C_pond = y_arr[0:num_sp].copy()
    Q_out_pond = max(Q_pf, 1e-9)
    tau_pond = V_pond / Q_out_pond

    R_pond = np.zeros(num_sp)
    k_La_pond = 20.0
    R_pond[6] = k_La_pond * (O2_sat_conc - max(0.0, C_pond[6])) / 86400.0

    transport_pond = (inflow_concs - C_pond) / max(tau_pond, 0.01)
    dydt[0:num_sp] = transport_pond + R_pond

    C_usz = y_arr[num_sp:2*num_sp].copy()
    transport_rate_usz = Q_pf / max(V_usz, 1e-9)
    transport_usz = transport_rate_usz * (C_pond - C_usz)

    k_nit1_usz_r, k_nit2_usz_r, k_den1_usz_r, k_den2_usz_r, k_anammox_usz_r, k_cod_aero_usz_r = k_arr_usz

    C_COD_usz = max(0.0, C_usz[0])
    C_NH4_N_usz = max(0.0, C_usz[2])
    C_NO2_N_usz = max(0.0, C_usz[3])
    C_NO3_N_usz = max(0.0, C_usz[4])
    C_O2_usz = max(0.0, C_usz[6])

    f_O2_inhib_usz = KIden / (KIden + C_O2_usz + eps)
    f_O2_lim_usz = C_O2_usz / (KOnit + C_O2_usz + eps)
    f_C_den_usz = C_COD_usz / (KCODden + C_COD_usz + eps)
    f_O2_penalty_usz = KIden / (KIden + C_O2_usz + eps)

    r_nit1_usz = k_nit1_usz_r * C_NH4_N_usz * f_O2_lim_usz
    r_nit2_usz = k_nit2_usz_r * C_NO2_N_usz * f_O2_lim_usz
    r_den1_usz = k_den1_usz_r * C_NO3_N_usz * f_O2_penalty_usz * f_C_den_usz
    r_den2_usz = k_den2_usz_r * C_NO2_N_usz * f_O2_penalty_usz * f_C_den_usz

    f_O2_inhib_anammox_usz = KI_anammox / (KI_anammox + C_O2_usz + eps)
    f_NH4_anammox_usz = C_NH4_N_usz / (K_NH4_anammox + C_NH4_N_usz + eps)
    f_NO2_anammox_usz = C_NO2_N_usz / (K_NO2_anammox + C_NO2_N_usz + eps)
    r_anammox_usz = k_anammox_usz_r * f_NH4_anammox_usz * f_NO2_anammox_usz * f_O2_inhib_anammox_usz

    f_O2_aer_usz = C_O2_usz / (K_O2_COD + C_O2_usz + eps)
    r_cod_aer_usz = k_cod_aero_usz_r * C_COD_usz * f_O2_aer_usz

    k_La_dynamic_usz = k_La_usz + (2.0 * Q_pf / 1000.0)
    oxygen_xfer_usz = k_La_dynamic_usz * (O2_sat_conc - C_O2_usz) / 86400.0

    denom_usz = 1.0 + kads_L_per_mg * C_NH4_N_usz
    theta_w_usz = max(theta_s * water_sat, 1e-6)
    dSeq_dC_usz = (kads_L_per_mg * Smax_mg_per_g) / (denom_usz * denom_usz)
    retardation_factor_usz = 1.0 + (rho_b_g_per_L / theta_w_usz) * dSeq_dC_usz

    dC_NH4_bio_usz = -r_nit1_usz - r_anammox_usz * y_NH4_anammox

    R_usz = np.zeros(num_sp)
    R_usz[0] = -(COD_per_NO3_to_NO2 * r_den1_usz + COD_per_NO2_to_N2 * r_den2_usz) - r_cod_aer_usz
    R_usz[1] = 0.0
    R_usz[2] = dC_NH4_bio_usz / retardation_factor_usz
    R_usz[3] = r_nit1_usz - r_nit2_usz + r_den1_usz - r_den2_usz - r_anammox_usz * y_NO2_anammox
    R_usz[4] = r_nit2_usz - r_den1_usz + r_anammox_usz * y_NO3_anammox
    R_usz[5] = r_den2_usz + r_anammox_usz * y_N2_anammox
    R_usz[6] = -(y_O2_NH4N * r_nit1_usz + y_O2_NO2N * r_nit2_usz) - r_cod_aer_usz + oxygen_xfer_usz

    dydt[num_sp:2*num_sp] = transport_usz + R_usz

    k_nit1_sz_r, k_nit2_sz_r, k_den1_sz_r, k_den2_sz_r, k_anammox_sz_r, k_cod_aero_sz_r = k_arr_sz

    V_tank = V_sz / N_tanks
    turnover_rate = Q_fs / max(V_tank, 1e-9)

    for i in range(N_tanks):
        if i == 0:
            Cin = C_usz
        else:
            prev_start = 2*num_sp + (i-1) * num_sp
            Cin = y_arr[prev_start:prev_start+num_sp].copy()

        start = 2*num_sp + i * num_sp
        C_tank = y_arr[start:start+num_sp].copy()
        transport_tank = turnover_rate * (Cin - C_tank)

        C_COD_sz = max(0.0, C_tank[0])
        C_NH4_N_sz = max(0.0, C_tank[2])
        C_NO2_N_sz = max(0.0, C_tank[3])
        C_NO3_N_sz = max(0.0, C_tank[4])
        C_O2_sz = max(0.0, C_tank[6])

        f_O2_inhib_sz = KIden / (KIden + C_O2_sz + eps)
        f_O2_lim_sz = C_O2_sz / (KOnit + C_O2_sz + eps)
        f_C_den_sz = C_COD_sz / (KCODden + C_COD_sz + eps)

        r_nit1_sz = k_nit1_sz_r * C_NH4_N_sz * f_O2_lim_sz
        r_nit2_sz = k_nit2_sz_r * C_NO2_N_sz * f_O2_lim_sz
        r_den1_sz = k_den1_sz_r * C_NO3_N_sz * f_O2_inhib_sz * f_C_den_sz
        r_den2_sz = k_den2_sz_r * C_NO2_N_sz * f_O2_inhib_sz * f_C_den_sz

        f_O2_inhib_anammox_sz = KI_anammox / (KI_anammox + C_O2_sz + eps)
        f_NH4_anammox_sz = C_NH4_N_sz / (K_NH4_anammox + C_NH4_N_sz + eps)
        f_NO2_anammox_sz = C_NO2_N_sz / (K_NO2_anammox + C_NO2_N_sz + eps)
        r_anammox_sz = k_anammox_sz_r * f_NH4_anammox_sz * f_NO2_anammox_sz * f_O2_inhib_anammox_sz

        f_O2_aer_sz = C_O2_sz / (K_O2_COD + C_O2_sz + eps)
        r_cod_aer_sz = k_cod_aero_sz_r * C_COD_sz * f_O2_aer_sz

        k_La_dynamic_sz = k_La_sz + (2.5 * Q_fs / 1000.0)
        oxygen_xfer_sz = k_La_dynamic_sz * (O2_sat_conc - C_O2_sz) / 86400.0

        denom_sz = 1.0 + kads_L_per_mg * C_NH4_N_sz
        theta_w_sz = max(theta_s * water_sat, 1e-6)
        dSeq_dC_sz = (kads_L_per_mg * Smax_mg_per_g) / (denom_sz * denom_sz)
        retardation_factor_sz = 1.0 + (rho_b_g_per_L / theta_w_sz) * dSeq_dC_sz

        dC_NH4_bio_sz = -r_nit1_sz - r_anammox_sz * y_NH4_anammox

        R_sz = np.zeros(num_sp)
        R_sz[0] = -(COD_per_NO3_to_NO2 * r_den1_sz + COD_per_NO2_to_N2 * r_den2_sz) - r_cod_aer_sz
        R_sz[1] = 0.0
        R_sz[2] = dC_NH4_bio_sz / retardation_factor_sz
        R_sz[3] = r_nit1_sz - r_nit2_sz + r_den1_sz - r_den2_sz - r_anammox_sz * y_NO2_anammox
        R_sz[4] = r_nit2_sz - r_den1_sz + r_anammox_sz * y_NO3_anammox
        R_sz[5] = r_den2_sz + r_anammox_sz * y_N2_anammox
        R_sz[6] = -(y_O2_NH4N * r_nit1_sz + y_O2_NO2N * r_nit2_sz) - r_cod_aer_sz + oxygen_xfer_sz

        dydt[start:start+num_sp] = transport_tank + R_sz

    return dydt

def read_experimental_data_both_zones(csv_file):
    try:
        df = pd.read_csv(csv_file)
        print(f"\nReading: {csv_file}")
        print(f"Columns: {list(df.columns)}, Rows: {len(df)}")

        required = ['NH4-N_sz', 'NO2-N_sz', 'NO3-N_sz', 'NH4-N_uz', 'NO2-N_uz', 'NO3-N_uz']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        data_points = []
        for _, row in df.iterrows():
            data_points.append({
                'saturated': {'NH4_N': float(row['NH4-N_sz']), 'NO2_N': float(row['NO2-N_sz']),
                             'NO3_N': float(row['NO3-N_sz'])},
                'unsaturated': {'NH4_N': float(row['NH4-N_uz']), 'NO2_N': float(row['NO2-N_uz']),
                               'NO3_N': float(row['NO3-N_uz'])}
            })

        avg_sat = {'NH4_N': df['NH4-N_sz'].mean(), 'NO2_N': df['NO2-N_sz'].mean(), 'NO3_N': df['NO3-N_sz'].mean()}
        avg_usz = {'NH4_N': df['NH4-N_uz'].mean(), 'NO2_N': df['NO2-N_uz'].mean(), 'NO3_N': df['NO3-N_uz'].mean()}
        std_sat = {'NH4_N': max(df['NH4-N_sz'].std(), 0.01), 'NO2_N': max(df['NO2-N_sz'].std(), 0.01),
          'NO3_N': max(df['NO3-N_sz'].std(), 0.01)}
        std_usz = {'NH4_N': max(df['NH4-N_uz'].std(), 0.01), 'NO2_N': max(df['NO2-N_uz'].std(), 0.01),
          'NO3_N': max(df['NO3-N_uz'].std(), 0.01)}

        print(f"\nSaturated EMC:   NH4={avg_sat['NH4_N']:.2f}, NO2={avg_sat['NO2_N']:.3f}, NO3={avg_sat['NO3_N']:.2f}")
        print(f"Unsaturated EMC: NH4={avg_usz['NH4_N']:.2f}, NO2={avg_usz['NO2_N']:.3f}, NO3={avg_usz['NO3_N']:.2f}")

        return {
            'averages': {'saturated': avg_sat, 'unsaturated': avg_usz},
            'std': {'saturated': std_sat, 'unsaturated': std_usz},
            'raw_data': data_points
        }
    except Exception as e:
        print(f"ERROR reading experimental data: {e}")
        return None

def read_flow_data(flow_file):
    try:
        df = pd.read_excel(flow_file) if flow_file.endswith('.xlsx') else pd.read_csv(flow_file)
        print(f"\nReading: {flow_file}")
        if 'time' not in df.columns and 'Time' in df.columns:
            df['time'] = df['Time']
        print(f"Time range: {df['time'].min():.0f} - {df['time'].max():.0f} s")
        return df
    except Exception as e:
        print(f"ERROR reading flow data: {e}")
        return None

def _compute_zone_volume_profile(flow_data, wet_phase):
    fallback = {
        'V_usz_wet_mean_mL': 50000.0,
        'V_usz_dry_mL':      50000.0,
        'V_sz_mean_mL':      100000.0,
        'T_wet_s':           0.0,
        'source':            'fallback — flow file missing or columns absent',
        'notes':             'dry-phase residual equals wet mean (no data)',
    }
    if flow_data is None or getattr(flow_data, 'empty', True) or wet_phase is None:
        return fallback
    try:
        start_s = float(wet_phase['start_time']) * 3600.0
        end_s   = float(wet_phase['end_time'])   * 3600.0
    except (KeyError, TypeError, ValueError):
        return fallback

    v_usz_col, v_sz_col = 'unsaturated_zone_volume_mL', 'saturated_zone_volume_mL'
    _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    if _trapz is None or v_usz_col not in flow_data.columns or v_sz_col not in flow_data.columns:
        return fallback

    t_full = flow_data['time'].values
    if len(t_full) < 2:
        return fallback
    v_usz_full = flow_data[v_usz_col].values
    v_sz_full  = flow_data[v_sz_col].values

    T_full = float(t_full[-1] - t_full[0])
    v_sz_mean = float(_trapz(v_sz_full, t_full) / T_full) if T_full > 0 else float(v_sz_full[0])

    v_usz_dry = float(np.nanmin(v_usz_full))

    mask = (t_full >= start_s) & (t_full <= end_s)
    wet_df = flow_data.loc[mask]
    T_wet = 0.0
    v_usz_wet_mean = v_usz_dry  # safe default if wet window is degenerate
    if not wet_df.empty and len(wet_df) >= 2:
        t_w = wet_df['time'].values
        v_w = wet_df[v_usz_col].values
        T_wet = float(t_w[-1] - t_w[0])
        if T_wet > 0.0:
            v_usz_wet_mean = float(_trapz(v_w, t_w) / T_wet)

    if not (v_usz_wet_mean > 0.0 and np.isfinite(v_usz_wet_mean)):
        v_usz_wet_mean = fallback['V_usz_wet_mean_mL']
    if not (v_usz_dry > 0.0 and np.isfinite(v_usz_dry)):
        v_usz_dry = v_usz_wet_mean
    if not (v_sz_mean > 0.0 and np.isfinite(v_sz_mean)):
        v_sz_mean = fallback['V_sz_mean_mL']

    return {
        'V_usz_wet_mean_mL': v_usz_wet_mean,
        'V_usz_dry_mL':      v_usz_dry,
        'V_sz_mean_mL':      v_sz_mean,
        'T_wet_s':           T_wet,
        'source':            'MPIRE flow file',
        'notes':             ('V_usz_wet = trapz mean in Qpipe>0.05 window; '
                              'V_usz_dry = min(V_usz) across file (drained residual); '
                              'V_sz = trapz mean over full file'),
    }

def _compute_zone_mean_volumes(flow_data, wet_phase):
    p = _compute_zone_volume_profile(flow_data, wet_phase)
    return p['V_usz_wet_mean_mL'], p['V_sz_mean_mL']

def calculate_emc_both_zones(results_df, min_flow=0.02):
    if results_df is None or results_df.empty:
        return None

    time_s = results_df['local_time_s'].values
    dt_s = np.diff(time_s)
    if len(dt_s) == 0:
        return None

    emc = {'unsaturated': {}, 'saturated': {}}

    Q_pf = results_df['Q_pf'].values
    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
        col = f'USZ_{sp}'
        if col in results_df.columns:
            C = results_df[col].values
            mass_flux = C * Q_pf / 1000.0
            if len(mass_flux) > 1:
                total_mass = np.sum(0.5 * (mass_flux[:-1] + mass_flux[1:]) * dt_s)
                total_vol = np.sum(0.5 * (Q_pf[:-1] + Q_pf[1:]) * dt_s) / 1000.0
                emc['unsaturated'][sp] = float(total_mass / total_vol) if total_vol > 0.001 else float(np.median(C))

    Q_pipe = results_df['Q_pipe'].values
    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
        col = f'SZ_{sp}'
        if col in results_df.columns:
            C = results_df[col].values
            mass_flux = C * Q_pipe / 1000.0
            if len(mass_flux) > 1:
                total_mass = np.sum(0.5 * (mass_flux[:-1] + mass_flux[1:]) * dt_s)
                total_vol = np.sum(0.5 * (Q_pipe[:-1] + Q_pipe[1:]) * dt_s) / 1000.0
                emc['saturated'][sp] = float(total_mass / total_vol) if total_vol > 0.001 else float(np.median(C))

    return emc

_Y_NH4_ANAMMOX = 1.0
_Y_NO2_ANAMMOX = 1.32
_Y_NO3_ANAMMOX = 0.26
_TN_REM_PER_AMX = _Y_NH4_ANAMMOX + _Y_NO2_ANAMMOX - _Y_NO3_ANAMMOX  # = 2.06

_N_PER_AMX_TO_N2 = 2.04
_N_PER_DEN_TO_N2 = 1.00

def _robust_solve_ivp(fun, t_span, y0, t_eval, rtol, atol):
    for method in ('LSODA', 'Radau', 'BDF'):
        try:
            sol = solve_ivp(fun, t_span=t_span, y0=y0, method=method,
                            t_eval=t_eval, rtol=rtol, atol=atol)
        except Exception:
            continue
        if sol is None or not getattr(sol, 'success', False):
            continue
        if not np.all(np.isfinite(sol.y)):
            continue
        return sol
    return None

def _rate_expressions_over_time(C_COD, C_NH4, C_NO2, C_NO3, C_O2,
                                 k_nit1, k_nit2, k_den1, k_den2, k_anammox,
                                 KCODden, KIden, KOnit,
                                 KI_anammox, K_NH4_anammox, K_NO2_anammox):
    eps = 1e-10

    C_COD = np.maximum(0.0, C_COD)
    C_NH4 = np.maximum(0.0, C_NH4)
    C_NO2 = np.maximum(0.0, C_NO2)
    C_NO3 = np.maximum(0.0, C_NO3)
    C_O2  = np.maximum(0.0, C_O2)

    f_O2_inhib = KIden / (KIden + C_O2 + eps)
    f_O2_lim   = C_O2 / (KOnit + C_O2 + eps)
    f_C_den    = C_COD / (KCODden + C_COD + eps)

    r_nit1 = k_nit1 * C_NH4 * f_O2_lim
    r_nit2 = k_nit2 * C_NO2 * f_O2_lim
    r_den1 = k_den1 * C_NO3 * f_O2_inhib * f_C_den
    r_den2 = k_den2 * C_NO2 * f_O2_inhib * f_C_den

    f_O2_inhib_amx = KI_anammox / (KI_anammox + C_O2 + eps)
    f_NH4_amx      = C_NH4 / (K_NH4_anammox + C_NH4 + eps)
    f_NO2_amx      = C_NO2 / (K_NO2_anammox + C_NO2 + eps)
    r_anammox      = k_anammox * f_NH4_amx * f_NO2_amx * f_O2_inhib_amx

    return {
        'nit1': r_nit1, 'nit2': r_nit2,
        'den1': r_den1, 'den2': r_den2,
        'anammox': r_anammox,
    }

def _integrate_rates_trapezoidal(t_seconds, rates_dict):
    t = np.asarray(t_seconds, dtype=float)
    if t.size < 2:
        return {k: 0.0 for k in rates_dict}
    dt = np.diff(t)
    out = {}
    for proc, r in rates_dict.items():
        r = np.asarray(r, dtype=float)
        out[proc] = float(np.sum(0.5 * (r[:-1] + r[1:]) * dt))
    return out

def _extract_model_constants(model):
    return {
        'KCODden': model.KCODden,
        'KIden':   model.KIden,
        'KOnit':   model.KOnit,
        'KI_anammox':    model.KI_anammox,
        'K_NH4_anammox': model.K_NH4_anammox,
        'K_NO2_anammox': model.K_NO2_anammox,
    }

def compute_process_contributions_wet(wet_result, k_arr_usz, k_arr_sz,
                                        model_const, N_tanks):
    if wet_result is None or 'solution' not in wet_result:
        return None

    sol = wet_result['solution']
    t_s = sol.t                         # seconds
    y = sol.y                           # shape (n_states, n_time)
    num_sp = 7
    mc = model_const

    usz_start = num_sp
    C_COD_u = y[usz_start + 0]
    C_NH4_u = y[usz_start + 2]
    C_NO2_u = y[usz_start + 3]
    C_NO3_u = y[usz_start + 4]
    C_O2_u  = y[usz_start + 6]

    rates_u = _rate_expressions_over_time(
        C_COD_u, C_NH4_u, C_NO2_u, C_NO3_u, C_O2_u,
        k_arr_usz[0], k_arr_usz[1], k_arr_usz[2], k_arr_usz[3], k_arr_usz[4],
        mc['KCODden'], mc['KIden'], mc['KOnit'],
        mc['KI_anammox'], mc['K_NH4_anammox'], mc['K_NO2_anammox'])
    usz_int = _integrate_rates_trapezoidal(t_s, rates_u)

    sz_total = {'nit1': 0.0, 'nit2': 0.0, 'den1': 0.0, 'den2': 0.0, 'anammox': 0.0}
    for i in range(N_tanks):
        start = 2 * num_sp + i * num_sp
        C_COD_s = y[start + 0]
        C_NH4_s = y[start + 2]
        C_NO2_s = y[start + 3]
        C_NO3_s = y[start + 4]
        C_O2_s  = y[start + 6]

        rates_s = _rate_expressions_over_time(
            C_COD_s, C_NH4_s, C_NO2_s, C_NO3_s, C_O2_s,
            k_arr_sz[0], k_arr_sz[1], k_arr_sz[2], k_arr_sz[3], k_arr_sz[4],
            mc['KCODden'], mc['KIden'], mc['KOnit'],
            mc['KI_anammox'], mc['K_NH4_anammox'], mc['K_NO2_anammox'])
        sz_int = _integrate_rates_trapezoidal(t_s, rates_s)
        for proc in sz_total:
            sz_total[proc] += sz_int[proc] / N_tanks

    return {'USZ': usz_int, 'SZ': sz_total}

def compute_process_contributions_dry(dry_result, k_arr_usz, k_arr_sz,
                                        model_const):
    if dry_result is None:
        return None

    mc = model_const
    t_s = np.asarray(dry_result['time_hours']) * 3600.0  # hours → seconds

    u = dry_result['unsaturated']
    rates_u = _rate_expressions_over_time(
        np.asarray(u['COD']), np.asarray(u['NH4_N']), np.asarray(u['NO2_N']),
        np.asarray(u['NO3_N']), np.asarray(u['O2']),
        k_arr_usz[0], k_arr_usz[1], k_arr_usz[2], k_arr_usz[3], k_arr_usz[4],
        mc['KCODden'], mc['KIden'], mc['KOnit'],
        mc['KI_anammox'], mc['K_NH4_anammox'], mc['K_NO2_anammox'])
    usz_int = _integrate_rates_trapezoidal(t_s, rates_u)

    s = dry_result['saturated']
    rates_s = _rate_expressions_over_time(
        np.asarray(s['COD']), np.asarray(s['NH4_N']), np.asarray(s['NO2_N']),
        np.asarray(s['NO3_N']), np.asarray(s['O2']),
        k_arr_sz[0], k_arr_sz[1], k_arr_sz[2], k_arr_sz[3], k_arr_sz[4],
        mc['KCODden'], mc['KIden'], mc['KOnit'],
        mc['KI_anammox'], mc['K_NH4_anammox'], mc['K_NO2_anammox'])
    sz_int = _integrate_rates_trapezoidal(t_s, rates_s)

    return {'USZ': usz_int, 'SZ': sz_int}

def compute_process_contributions_dry_partial(dry_result, k_arr_usz, k_arr_sz,
                                                 model_const, t_cutoff_h):
    if dry_result is None:
        return None

    mc = model_const
    t_h = np.asarray(dry_result['time_hours'])
    t_s = t_h * 3600.0

    t_cut_s = float(t_cutoff_h) * 3600.0
    if t_s[-1] < t_cut_s:
        mask = np.ones_like(t_s, dtype=bool)
    else:
        mask = t_s <= t_cut_s
        if mask.sum() < 2:
            mask[:2] = True

    t_s_m = t_s[mask]

    u = dry_result['unsaturated']
    rates_u = _rate_expressions_over_time(
        np.asarray(u['COD'])[mask], np.asarray(u['NH4_N'])[mask],
        np.asarray(u['NO2_N'])[mask], np.asarray(u['NO3_N'])[mask],
        np.asarray(u['O2'])[mask],
        k_arr_usz[0], k_arr_usz[1], k_arr_usz[2], k_arr_usz[3], k_arr_usz[4],
        mc['KCODden'], mc['KIden'], mc['KOnit'],
        mc['KI_anammox'], mc['K_NH4_anammox'], mc['K_NO2_anammox'])
    usz_int = _integrate_rates_trapezoidal(t_s_m, rates_u)

    s = dry_result['saturated']
    rates_s = _rate_expressions_over_time(
        np.asarray(s['COD'])[mask], np.asarray(s['NH4_N'])[mask],
        np.asarray(s['NO2_N'])[mask], np.asarray(s['NO3_N'])[mask],
        np.asarray(s['O2'])[mask],
        k_arr_sz[0], k_arr_sz[1], k_arr_sz[2], k_arr_sz[3], k_arr_sz[4],
        mc['KCODden'], mc['KIden'], mc['KOnit'],
        mc['KI_anammox'], mc['K_NH4_anammox'], mc['K_NO2_anammox'])
    sz_int = _integrate_rates_trapezoidal(t_s_m, rates_s)

    return {'USZ': usz_int, 'SZ': sz_int}

def compute_process_contributions_sz_batch(sz_batch_result, sz_params, model_const):
    if sz_batch_result is None:
        return None

    mc = model_const
    t_s = np.asarray(sz_batch_result['time_hours']) * 3600.0

    s = sz_batch_result['saturated']
    k_nit1, k_nit2, k_den1, k_den2, k_amx = sz_params
    rates_s = _rate_expressions_over_time(
        np.asarray(s['COD']), np.asarray(s['NH4_N']), np.asarray(s['NO2_N']),
        np.asarray(s['NO3_N']), np.asarray(s['O2']),
        k_nit1, k_nit2, k_den1, k_den2, k_amx,
        mc['KCODden'], mc['KIden'], mc['KOnit'],
        mc['KI_anammox'], mc['K_NH4_anammox'], mc['K_NO2_anammox'])
    sz_int = _integrate_rates_trapezoidal(t_s, rates_s)

    zero = {'nit1': 0.0, 'nit2': 0.0, 'den1': 0.0, 'den2': 0.0, 'anammox': 0.0}
    return {'USZ': dict(zero), 'SZ': sz_int}

def _combine_integrated_rates(*contribs):
    combined = {'USZ': {'nit1': 0.0, 'nit2': 0.0, 'den1': 0.0, 'den2': 0.0, 'anammox': 0.0},
                'SZ':  {'nit1': 0.0, 'nit2': 0.0, 'den1': 0.0, 'den2': 0.0, 'anammox': 0.0}}
    for c in contribs:
        if c is None:
            continue
        for zone in ['USZ', 'SZ']:
            for proc, val in c.get(zone, {}).items():
                combined[zone][proc] += val
    return combined

def summarize_process_contributions(integrated_rates):
    out = {}
    for zone, r in integrated_rates.items():
        tn_via_den = r['den2']                        # 1.0 N per unit r_den2
        tn_via_amx = r['anammox'] * _TN_REM_PER_AMX   # 2.06 N per unit r_anammox
        tn_total   = tn_via_den + tn_via_amx

        nh4_via_nit = r['nit1']                              # 1.0 N per unit r_nit1
        nh4_via_amx = r['anammox'] * _Y_NH4_ANAMMOX          # 1.0 N per unit r_anammox
        nh4_total   = nh4_via_nit + nh4_via_amx

        n2_via_den = r['den2']    * _N_PER_DEN_TO_N2   # 1.00 N → N2 per unit r_den2
        n2_via_amx = r['anammox'] * _N_PER_AMX_TO_N2   # 2.04 N → N2 per unit r_amx
        n2_total   = n2_via_den + n2_via_amx

        def _pct(num, denom):
            return float(100.0 * num / denom) if denom > 1e-12 else float('nan')

        out[zone] = {
            'TN_mass_removed_mgL':             tn_total,
            'TN_mass_by_denitrification_mgL':  float(tn_via_den),
            'TN_mass_by_anammox_mgL':          float(tn_via_amx),
            'TN_pct_by_denitrification':       _pct(tn_via_den, tn_total),
            'TN_pct_by_anammox':               _pct(tn_via_amx, tn_total),
            'NH4_mass_consumed_mgL':           nh4_total,
            'NH4_mass_by_nitrification_mgL':   float(nh4_via_nit),
            'NH4_mass_by_anammox_mgL':         float(nh4_via_amx),
            'NH4_pct_by_nitrification':        _pct(nh4_via_nit, nh4_total),
            'NH4_pct_by_anammox':              _pct(nh4_via_amx, nh4_total),
            'N2_mass_produced_mgN_per_L':            float(n2_total),
            'N2_mass_by_denitrification_mgN_per_L':  float(n2_via_den),
            'N2_mass_by_anammox_mgN_per_L':          float(n2_via_amx),
            'N2_pct_by_denitrification':       _pct(n2_via_den, n2_total),
            'N2_pct_by_anammox':               _pct(n2_via_amx, n2_total),
            'integrated_rates':                dict(r),
        }
    return out

def compute_removal_efficiency(inflow_concs, usz_emc, sz_emc):
    def _tn(d):
        return float(d.get('NH4_N', 0.0) + d.get('NO2_N', 0.0) + d.get('NO3_N', 0.0))

    tn_in     = _tn(inflow_concs)
    tn_usz    = _tn(usz_emc)
    tn_sz     = _tn(sz_emc)

    nh4_in    = float(inflow_concs.get('NH4_N', 0.0))
    nh4_usz   = float(usz_emc.get('NH4_N', 0.0))
    nh4_sz    = float(sz_emc.get('NH4_N', 0.0))

    def _pct(a, b):
        return float(100.0 * (a - b) / a) if a > 1e-12 else float('nan')

    return {
        'USZ': {
            'TN_in_mgL':  tn_in, 'TN_out_mgL': tn_usz,
            'TN_removal_pct':  _pct(tn_in, tn_usz),
            'NH4_in_mgL': nh4_in, 'NH4_out_mgL': nh4_usz,
            'NH4_removal_pct': _pct(nh4_in, nh4_usz),
        },
        'SZ': {
            'TN_in_mgL':  tn_usz, 'TN_out_mgL': tn_sz,
            'TN_removal_pct':  _pct(tn_usz, tn_sz),
            'NH4_in_mgL': nh4_usz, 'NH4_out_mgL': nh4_sz,
            'NH4_removal_pct': _pct(nh4_usz, nh4_sz),
        },
        'Overall': {
            'TN_in_mgL':  tn_in, 'TN_out_mgL': tn_sz,
            'TN_removal_pct':  _pct(tn_in, tn_sz),
            'NH4_in_mgL': nh4_in, 'NH4_out_mgL': nh4_sz,
            'NH4_removal_pct': _pct(nh4_in, nh4_sz),
        },
    }

class HybridAnammoxModel:

    def __init__(self, exp_data, config, additional_datasets=None):
        if exp_data is None or config is None:
            raise ValueError("Both experimental data and config are required")

        self.water_saturation = {'unsaturated': 0.4, 'saturated': 1.0}
        self.theta_s = 0.45
        self.depth_factor = 0.8

        self.KIden = 0.6

        self.KI_anammox = 0.5

        self.KOnit = 0.2

        self.KO_AOB = self.KOnit
        self.KO_NOB = self.KOnit
        self.anammox_o2_hill_n = 1.0
        self._best_spinup_usz_ics = None

        self.K_NH4_anammox = 0.3
        self.K_NO2_anammox = 0.15

        self.KCODden = 30.0

        self.O2_sat_conc = 8.24

        self.k_La_unsaturated = 5.5   # 1/day - dry phase USZ
        self.k_La_saturated = 4.0     # 1/day (with built-in temporal decay)
        self.k_cod_aero_d = 0.30

        self.sz_batch_initial_o2 = 4.5

        self.T = 25.0
        self.theta_nit = 1.062
        self.theta_den = 1.062
        self.theta_anammox = 1.08

        self.rate_distributions = {
            'nitritation': {'type': 'truncnorm', 'mu': 1.0, 'sigma': 1.0, 'range': (0.01, 2.4)},
            'nitratation': {'type': 'truncnorm', 'mu': 2.0, 'sigma': 1.5, 'range': (0.01, 2.4)},
            'denitrification': {'type': 'uniform', 'range': (0.05, 5.0)},
            'anammox_unsaturated': {'type': 'truncnorm', 'mu': 0.50, 'sigma': 0.50, 'range': (0.05, 1.6)},
            'anammox_saturated': {'type': 'truncnorm', 'mu': 0.80, 'sigma': 0.50, 'range': (0.05, 1.6)}
        }

        self.stage1_sz_species_weights = {'NH4_N': 1.0, 'NO2_N': 1.0, 'NO3_N': 1.0}
        self.stage2_usz_species_weights = {'NH4_N': 1.0, 'NO2_N': 1.0, 'NO3_N': 1.0}
        self.stage2_sz_species_weights = {'NH4_N': 1.0, 'NO2_N': 1.0, 'NO3_N': 1.0}

        self.default_cod_values = {
            'unsaturated': config['cod_after_unsaturated'],
            'saturated': config['cod_after_saturated']
        }
        self.default_do_values = {
            'unsaturated': config['do_after_unsaturated'],
            'saturated': config['do_after_saturated']
        }
        self.dry_duration = config['dry_duration']

        self.exp_data = exp_data
        self.config = config

        self.all_datasets = [{
            'exp_data': exp_data,
            'config': config,
            'dry_duration': config['dry_duration'],
            'label': config.get('name', f"Dataset (dry={config['dry_duration']}h)"),
            '_sz_batch_ic': None,
            '_sz_end_of_dry': None,
        }]
        if additional_datasets:
            for add_exp, add_cfg in additional_datasets:
                self.all_datasets.append({
                    'exp_data': add_exp,
                    'config': add_cfg,
                    'dry_duration': add_cfg['dry_duration'],
                    'label': add_cfg.get('name', f"Dataset (dry={add_cfg['dry_duration']}h)"),
                    '_sz_batch_ic': None,
                    '_sz_end_of_dry': None,
                })
        self.n_datasets = len(self.all_datasets)
        if self.n_datasets > 1:
            print(f"  Multi-dataset mode: {self.n_datasets} datasets")
            for i, ds in enumerate(self.all_datasets):
                print(f"    [{i}] {ds['label']} (dry={ds['dry_duration']}h)")

        self.STAGE1_PARAM_NAMES = [
            'k_nit1_sat', 'k_nit2_sat',
            'k_den1_sat', 'k_den2_sat',
            'k_anammox_sat'
        ]
        self.STAGE1_PROCESS_TYPES = [
            'nitritation', 'nitratation',
            'denitrification', 'denitrification',
            'anammox_saturated'
        ]
        self.n_stage1_params = 5

        self.STAGE2_KINETIC_NAMES = [
            'k_nit1_uns', 'k_nit2_uns',
            'k_den1_uns', 'k_den2_uns',
            'k_anammox_uns'
        ]
        self.STAGE2_KINETIC_PROCESS_TYPES = [
            'nitritation', 'nitratation',
            'denitrification', 'denitrification',
            'anammox_unsaturated'
        ]
        self.STAGE2_PARAM_NAMES = self.STAGE2_KINETIC_NAMES  # No IC params
        self.n_stage2_kinetics = 5
        self.n_stage2_params = self.n_stage2_kinetics  # 5 (was 9)

        self.max_spinup_cycles_mcmc = 5     # Fewer cycles during MCMC (speed)
        self.max_spinup_cycles_full = 10    # Full cycles for ensemble/visualization
        self.spinup_convergence_tol = 0.05  # 5% relative change threshold
        self.spinup_abs_tol = 0.5           # Absolute tolerance (mg/L) to avoid

        self.obs_error_model = {
            'NH4_N': {'rel_floor': 0.20, 'abs_floor': 0.05},
            'NO2_N': {'rel_floor': 0.20, 'abs_floor': 0.01},
            'NO3_N': {'rel_floor': 0.10, 'abs_floor': 0.10},
        }

        self.ALL_PARAM_NAMES = [
            'k_nit1_uns', 'k_nit1_sat',
            'k_nit2_uns', 'k_nit2_sat',
            'k_den1_uns', 'k_den1_sat',
            'k_den2_uns', 'k_den2_sat',
            'k_anammox_uns', 'k_anammox_sat',
        ]

        self.stage1_result = None
        self.stage2_result = None
        self._sz_end_of_dry = None  # SZ ICs derived from Stage 1

    def _transform_unit_to_physical(self, unit_val, process_type):
        dist_params = self.rate_distributions[process_type]
        p = np.clip(unit_val, 1e-6, 1.0 - 1e-6)

        if dist_params['type'] == 'truncnorm':
            min_val, max_val = dist_params['range']
            mu, sigma = dist_params['mu'], dist_params['sigma']
            a, b = (min_val - mu) / sigma, (max_val - mu) / sigma
            value = truncnorm.ppf(p, a, b, loc=mu, scale=sigma)
            return np.clip(value, min_val, max_val)
        else:
            min_val, max_val = dist_params.get('range', (0, 1))
            return min_val + p * (max_val - min_val)

    def _obs_sigma(self, species, exp_mean, data_std=None):
        cfg = self.obs_error_model.get(species,
                                       {'rel_floor': 0.20, 'abs_floor': 0.05})
        floor = max(cfg['rel_floor'] * abs(float(exp_mean)), cfg['abs_floor'])
        if data_std is not None and np.isfinite(data_std) and data_std > 0:
            return max(float(data_std), floor)
        return floor

    def transform_stage1_params(self, unit_params):
        physical = np.zeros(self.n_stage1_params)
        for i in range(self.n_stage1_params):
            physical[i] = self._transform_unit_to_physical(
                unit_params[i], self.STAGE1_PROCESS_TYPES[i])
        return physical

    def transform_stage2_params(self, unit_params):
        physical = np.zeros(self.n_stage2_params)

        for i in range(self.n_stage2_kinetics):
            physical[i] = self._transform_unit_to_physical(
                unit_params[i], self.STAGE2_KINETIC_PROCESS_TYPES[i])

        return physical

    def _build_k_arr_sz(self, k_nit1_sat, k_nit2_sat, k_den1_sat, k_den2_sat, k_anammox_sat):
        T = self.T
        return np.array([
            k_nit1_sat * (self.theta_nit ** (T - 20)) / 86400,
            k_nit2_sat * (self.theta_nit ** (T - 20)) / 86400,
            k_den1_sat * (self.theta_den ** (T - 20)) / 86400,
            k_den2_sat * (self.theta_den ** (T - 20)) / 86400,
            k_anammox_sat * (self.theta_anammox ** (T - 20)) / 86400,
            self.k_cod_aero_d * (1.07 ** (T - 20)) / 86400
        ], dtype=np.float64)

    def _build_k_arr_usz(self, k_nit1_uns, k_nit2_uns, k_den1_uns, k_den2_uns, k_anammox_uns):
        T = self.T
        return np.array([
            k_nit1_uns * (self.theta_nit ** (T - 20)) / 86400,
            k_nit2_uns * (self.theta_nit ** (T - 20)) / 86400,
            k_den1_uns * (self.theta_den ** (T - 20)) / 86400,
            k_den2_uns * (self.theta_den ** (T - 20)) / 86400,
            k_anammox_uns * (self.theta_anammox ** (T - 20)) / 86400,
            self.k_cod_aero_d * (1.07 ** (T - 20)) / 86400
        ], dtype=np.float64)

    def _get_best_sz_batch_ic(self, dry_duration, prediction_inflow=None):
        tol = 0.5  # hours tolerance for matching

        sorted_ds = sorted(self.all_datasets, key=lambda d: d['dry_duration'])

        for ds in sorted_ds:
            if abs(ds['dry_duration'] - dry_duration) < tol:
                usz_emc = ds['exp_data']['averages']['unsaturated']
                return {
                    'NH4_N': usz_emc['NH4_N'],
                    'NO2_N': usz_emc['NO2_N'],
                    'NO3_N': usz_emc['NO3_N'],
                    'COD': ds['config'].get('cod_after_unsaturated',
                                            self.default_cod_values['unsaturated']),
                    'O2': self.sz_batch_initial_o2,
                    'source': f"observed ({ds['dry_duration']:.0f}h dataset)"
                }

        if len(sorted_ds) >= 2:
            durations = [ds['dry_duration'] for ds in sorted_ds]

            below = [ds for ds in sorted_ds if ds['dry_duration'] < dry_duration]
            above = [ds for ds in sorted_ds if ds['dry_duration'] > dry_duration]

            if below and above:
                ds_lo = below[-1]   # nearest below
                ds_hi = above[0]    # nearest above
                t_lo = ds_lo['dry_duration']
                t_hi = ds_hi['dry_duration']
                frac = (dry_duration - t_lo) / (t_hi - t_lo)

                usz_lo = ds_lo['exp_data']['averages']['unsaturated']
                usz_hi = ds_hi['exp_data']['averages']['unsaturated']

                ic = {}
                for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                    ic[sp] = usz_lo[sp] + frac * (usz_hi[sp] - usz_lo[sp])

                ic['COD'] = self.default_cod_values['unsaturated']
                ic['O2'] = self.sz_batch_initial_o2
                ic['source'] = (f"interpolated ({t_lo:.0f}h→{t_hi:.0f}h, "
                                f"frac={frac:.2f})")
                return ic

            nearest = min(sorted_ds,
                         key=lambda ds: abs(ds['dry_duration'] - dry_duration))
            usz_emc = nearest['exp_data']['averages']['unsaturated']
            return {
                'NH4_N': usz_emc['NH4_N'],
                'NO2_N': usz_emc['NO2_N'],
                'NO3_N': usz_emc['NO3_N'],
                'COD': nearest['config'].get('cod_after_unsaturated',
                                             self.default_cod_values['unsaturated']),
                'O2': self.sz_batch_initial_o2,
                'source': f"nearest ({nearest['dry_duration']:.0f}h dataset)"
            }

        ds = sorted_ds[0]
        usz_emc = ds['exp_data']['averages']['unsaturated']
        return {
            'NH4_N': usz_emc['NH4_N'],
            'NO2_N': usz_emc['NO2_N'],
            'NO3_N': usz_emc['NO3_N'],
            'COD': self.default_cod_values['unsaturated'],
            'O2': self.sz_batch_initial_o2,
            'source': f"single dataset ({ds['dry_duration']:.0f}h)"
        }

    def setup_calibration(self, flow_data, inflow_concs, N_tanks=3):
        self.calibration_data = {
            'flow_data': flow_data,
            'inflow_concentrations': inflow_concs,
            'N_tanks': N_tanks
        }

        time_hours = flow_data['time'].values / 3600.0
        flow_rates = flow_data['Qpipe'].values

        wet_phases = []
        in_wet = False
        phase_start = None

        for i in range(len(flow_rates)):
            if flow_rates[i] > 0.05 and not in_wet:
                in_wet = True
                phase_start = time_hours[i]
            elif flow_rates[i] <= 0.05 and in_wet:
                in_wet = False
                wet_phases.append({
                    'start_time': phase_start,
                    'end_time': time_hours[i],
                    'duration': time_hours[i] - phase_start
                })

        if in_wet and phase_start is not None:
            wet_phases.append({
                'start_time': phase_start,
                'end_time': time_hours[-1],
                'duration': time_hours[-1] - phase_start
            })

        self.calibration_data['wet_phases'] = wet_phases
        print(f"Setup complete. Found {len(wet_phases)} wet phases.")
        return wet_phases

    def simulate_sz_batch(self, sz_params_physical, initial_conditions, duration_hours):
        try:
            k_nit1_sat, k_nit2_sat, k_den1_sat, k_den2_sat, k_anammox_sat = sz_params_physical

            k_arr_sz = self._build_k_arr_sz(k_nit1_sat, k_nit2_sat, k_den1_sat,
                                             k_den2_sat, k_anammox_sat)
            k_arr_usz = np.zeros(6, dtype=np.float64)

            ic = initial_conditions
            usz_y0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            sz_y0 = [ic['COD'], 0.0, ic['NH4_N'], ic['NO2_N'], ic['NO3_N'], 0.0, ic['O2']]

            initial_y0 = np.array(usz_y0 + sz_y0, dtype=np.float64)

            t_span_seconds = (0, duration_hours * 3600)
            t_eval = np.linspace(0, duration_hours * 3600, int(duration_hours * 10))

            def ode_wrapper(t, y):
                return anammox_ode_dry_phase(
                    t, y, k_arr_usz, k_arr_sz,
                    self.water_saturation['unsaturated'], self.water_saturation['saturated'],
                    self.KCODden, self.KIden, self.KOnit,
                    self.KI_anammox, self.K_NH4_anammox, self.K_NO2_anammox,
                    self.O2_sat_conc, self.k_La_unsaturated, self.k_La_saturated,
                    self.theta_s, self.depth_factor
                )

            try:
                solution = _robust_solve_ivp(ode_wrapper, t_span=t_span_seconds, y0=initial_y0,
                                              t_eval=t_eval, rtol=1e-6, atol=1e-8)
            except Exception:
                return None

            if solution is None or not solution.success:
                return None

            num_sp = 7
            return {
                'time_hours': solution.t / 3600,
                'saturated': {
                    'COD': solution.y[num_sp], 'NH4_N': solution.y[num_sp + 2],
                    'NO2_N': solution.y[num_sp + 3], 'NO3_N': solution.y[num_sp + 4],
                    'N2_den': solution.y[num_sp + 5], 'O2': solution.y[num_sp + 6]
                },
                'final_state_sz': {
                    'COD': float(solution.y[num_sp, -1]),
                    'NH4_N': float(solution.y[num_sp + 2, -1]),
                    'NO2_N': float(solution.y[num_sp + 3, -1]),
                    'NO3_N': float(solution.y[num_sp + 4, -1]),
                    'O2': float(solution.y[num_sp + 6, -1])
                }
            }
        except Exception:
            return None

    def stage1_log_likelihood(self, unit_params):
        sz_physical = self.transform_stage1_params(unit_params)

        if not hasattr(self, 'calibration_data') or not self.calibration_data:
            return -1e10

        flow_data = self.calibration_data['flow_data']
        inflow = self.calibration_data['inflow_concentrations']
        wet_phases = self.calibration_data.get('wet_phases', [])
        N_tanks = self.calibration_data.get('N_tanks', 3)

        if not wet_phases:
            return -1e10

        wet_phase = wet_phases[0]

        k_arr_sz = self._build_k_arr_sz(*sz_physical)

        k_arr_usz_default = self._build_k_arr_usz(3.0, 6.0, 1.5, 1.5, 0.5)

        log_lik = 0.0
        n_valid = 0

        for ds in self.all_datasets:
            if ds['_sz_batch_ic'] is None:
                continue

            batch_result = self.simulate_sz_batch(
                sz_physical, ds['_sz_batch_ic'], ds['dry_duration']
            )
            if batch_result is None:
                return -1e10

            sz_end_of_dry = batch_result['final_state_sz']

            usz_emc = ds['exp_data']['averages']['unsaturated']
            wet_ic = {
                'unsaturated': {
                    'COD': ds['config'].get('cod_after_unsaturated',
                                            self.default_cod_values['unsaturated']),
                    'NH4_N': usz_emc['NH4_N'],
                    'NO2_N': usz_emc['NO2_N'],
                    'NO3_N': usz_emc['NO3_N'],
                    'O2': ds['config'].get('do_after_unsaturated',
                                           self.default_do_values['unsaturated'])
                },
                'saturated': sz_end_of_dry
            }

            wet_result = self.simulate_wet_phase(
                k_arr_usz_default, k_arr_sz, flow_data, inflow,
                wet_ic, wet_phase, N_tanks
            )
            if wet_result is None:
                return -1e10

            emc = calculate_emc_both_zones(wet_result['results'])
            if emc is None:
                return -1e10

            exp_sz = ds['exp_data']['averages']['saturated']
            std_sz = ds['exp_data']['std']['saturated']

            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                model_val = emc['saturated'].get(sp)
                if model_val is None or not np.isfinite(model_val):
                    return -1e10

                exp_mean = exp_sz[sp]
                exp_std = std_sz.get(sp, 1.0)
                sigma = self._obs_sigma(sp, exp_mean, exp_std)
                residual = (model_val - exp_mean) / sigma
                species_weight = self.stage1_sz_species_weights.get(sp, 1.0)
                log_lik += -0.5 * species_weight * (residual ** 2)
                n_valid += 1

        return log_lik if n_valid > 0 else -1e10

    def run_stage1_mcmc(self, n_iterations=10000, burnin=2000):
        print(f"\n{'='*70}")
        print("STAGE 1: SATURATED ZONE KINETICS CALIBRATION")
        print(f"{'='*70}")
        print(f"Method: USZ EMC → SZ batch → wet phase → SZ EMC (corrected)")
        print(f"  Batch endpoint is SZ IC for wet phase, NOT the SZ EMC target.")
        print(f"  This allows fast SZ rates even at long dry durations.")
        print(f"Datasets: {self.n_datasets}")
        print(f"Parameters: {self.n_stage1_params} ({', '.join(self.STAGE1_PARAM_NAMES)})")
        print(f"Iterations: {n_iterations}, Burnin: {burnin}")
        print(f"{'='*70}")

        for ds in self.all_datasets:
            usz_emc = ds['exp_data']['averages']['unsaturated']
            ds['_sz_batch_ic'] = {
                'NH4_N': usz_emc['NH4_N'],
                'NO2_N': usz_emc['NO2_N'],
                'NO3_N': usz_emc['NO3_N'],
                'COD': self.default_cod_values['unsaturated'],
                'O2': self.sz_batch_initial_o2
            }
            print(f"\n  [{ds['label']}] SZ batch IC (= USZ EMC):")
            for key, val in ds['_sz_batch_ic'].items():
                print(f"    {key} = {val:.3f} mg/L")

            exp_sz = ds['exp_data']['averages']['saturated']
            print(f"  Target SZ EMC: NH4={exp_sz['NH4_N']:.2f}, "
                  f"NO2={exp_sz['NO2_N']:.3f}, NO3={exp_sz['NO3_N']:.2f}")

        self._sz_batch_ic = self.all_datasets[0]['_sz_batch_ic']

        exp_sz = self.exp_data['averages']['saturated']

        n_params = self.n_stage1_params
        current_params = np.random.uniform(0.0, 1.0, size=n_params)
        current_ll = self.stage1_log_likelihood(current_params)

        for _ in range(200):
            if np.isfinite(current_ll):
                break
            current_params = np.random.uniform(0.0, 1.0, size=n_params)
            current_ll = self.stage1_log_likelihood(current_params)

        if not np.isfinite(current_ll):
            print("ERROR: Could not find valid starting point")
            return None

        chain = np.zeros((n_iterations, n_params))
        ll_chain = np.zeros(n_iterations)
        proposal_widths = np.full(n_params, 0.05)
        n_accepted_per_param = np.zeros(n_params)
        n_proposed_per_param = np.zeros(n_params)

        print(f"  Initial LL: {current_ll:.3f}")

        for i in tqdm(range(n_iterations), desc="Stage 1 MCMC"):
            for p_idx in range(n_params):
                proposal = current_params.copy()
                proposal[p_idx] += np.random.normal(0, proposal_widths[p_idx])
                proposal[p_idx] = np.clip(proposal[p_idx], 0.0, 1.0)
                n_proposed_per_param[p_idx] += 1

                proposal_ll = self.stage1_log_likelihood(proposal)

                if np.isfinite(proposal_ll):
                    log_alpha = proposal_ll - current_ll
                    if i < burnin / 2:
                        log_alpha /= 1.2

                    if np.log(np.random.rand()) < log_alpha:
                        current_params = proposal
                        current_ll = proposal_ll
                        n_accepted_per_param[p_idx] += 1

            chain[i] = current_params
            ll_chain[i] = current_ll

            if (i + 1) % 500 == 0:
                for p_idx in range(n_params):
                    if n_proposed_per_param[p_idx] > 0:
                        rate = n_accepted_per_param[p_idx] / n_proposed_per_param[p_idx]
                        if rate < 0.20:
                            proposal_widths[p_idx] *= 0.8
                        elif rate > 0.50:
                            proposal_widths[p_idx] *= 1.2
                        proposal_widths[p_idx] = np.clip(proposal_widths[p_idx], 0.005, 0.3)
                n_accepted_per_param[:] = 0
                n_proposed_per_param[:] = 0

            if (i + 1) % 1000 == 0:
                phys = self.transform_stage1_params(current_params)
                print(f"    Iter {i+1}: LL={current_ll:.3f}, "
                      f"k_nit1_sat={phys[0]:.3f}, k_anx_sat={phys[4]:.3f}, "
                      f"pw=[{', '.join(f'{w:.4f}' for w in proposal_widths)}]")

        n_unique = len(np.unique(chain[burnin:, 0]))
        acc_rate = n_unique / max(1, n_iterations - burnin)
        print(f"  Acceptance rate: {acc_rate:.3f}")

        post_burnin = chain[burnin::2]
        post_burnin_physical = np.zeros_like(post_burnin)
        for i, p in enumerate(post_burnin):
            post_burnin_physical[i] = self.transform_stage1_params(p)

        best_params = np.median(post_burnin_physical, axis=0)

        k_arr_sz_best = self._build_k_arr_sz(*best_params)
        k_arr_usz_default = self._build_k_arr_usz(3.0, 6.0, 1.5, 1.5, 0.5)

        flow_data = self.calibration_data['flow_data']
        inflow = self.calibration_data['inflow_concentrations']
        wet_phase = self.calibration_data['wet_phases'][0]
        N_tanks = self.calibration_data['N_tanks']

        print(f"\n--- Stage 1 Fit (median params, wet-phase corrected EMC) ---")
        for ds in self.all_datasets:
            if ds['_sz_batch_ic'] is None:
                continue
            best_sim = self.simulate_sz_batch(best_params, ds['_sz_batch_ic'], ds['dry_duration'])
            if best_sim is None:
                print(f"  [{ds['label']}] Batch failed")
                continue

            batch_end = best_sim['final_state_sz']
            print(f"\n  [{ds['label']}] (dry={ds['dry_duration']}h)")
            print(f"    SZ batch endpoint: NH4={batch_end['NH4_N']:.3f}, "
                  f"NO2={batch_end['NO2_N']:.3f}, NO3={batch_end['NO3_N']:.3f}")

            usz_emc = ds['exp_data']['averages']['unsaturated']
            wet_ic = {
                'unsaturated': {
                    'COD': ds['config'].get('cod_after_unsaturated',
                                            self.default_cod_values['unsaturated']),
                    'NH4_N': usz_emc['NH4_N'],
                    'NO2_N': usz_emc['NO2_N'],
                    'NO3_N': usz_emc['NO3_N'],
                    'O2': ds['config'].get('do_after_unsaturated',
                                           self.default_do_values['unsaturated'])
                },
                'saturated': batch_end
            }
            wet_result = self.simulate_wet_phase(
                k_arr_usz_default, k_arr_sz_best, flow_data, inflow,
                wet_ic, wet_phase, N_tanks
            )
            if wet_result is not None:
                emc = calculate_emc_both_zones(wet_result['results'])
                if emc is not None:
                    exp_sz = ds['exp_data']['averages']['saturated']
                    print(f"    SZ wet-phase EMC vs Observed:")
                    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                        pred = emc['saturated'].get(sp, float('nan'))
                        obs = exp_sz[sp]
                        err = 100 * abs(pred - obs) / max(obs, 0.001)
                        status = "✓" if err < 25 else ("~" if err < 50 else "✗")
                        print(f"      {sp}: Pred={pred:.3f}, Obs={obs:.3f}, "
                              f"Error={err:.1f}% {status}")
                else:
                    print(f"    WARNING: EMC calculation failed for {ds['label']}")
            else:
                print(f"    WARNING: Wet phase failed for {ds['label']}")

        print(f"\n--- Stage 1 Calibrated SZ Rate Constants ---")
        for i, name in enumerate(self.STAGE1_PARAM_NAMES):
            vals = post_burnin_physical[:, i]
            print(f"  {name}: median={np.median(vals):.4f}, "
                  f"95%CI=[{np.percentile(vals, 2.5):.4f}, {np.percentile(vals, 97.5):.4f}]")

        k_nit1_upper = self.rate_distributions['nitritation']['range'][1]
        k_nit1_sat_vals = post_burnin_physical[:, 0]
        pct_near_upper = 100.0 * np.mean(k_nit1_sat_vals > 0.95 * k_nit1_upper)
        if pct_near_upper > 20.0:
            print(f"  WARNING: {pct_near_upper:.1f}% of k_nit1_sat posterior samples are near the upper bound "
                  f"({k_nit1_upper:.2f}/day). Persistent high NH4 is likely a capacity/oxygen limitation issue.")

        self.stage1_result = {
            'chain_physical': post_burnin_physical,
            'chain_unit': post_burnin,
            'll_chain': ll_chain,
            'acceptance_rate': acc_rate,
            'best_params': best_params
        }

        print(f"\n--- Precomputing SZ end-of-dry states (link to Stage 2) ---")
        for ds in self.all_datasets:
            batch_result = self.simulate_sz_batch(
                best_params, ds['_sz_batch_ic'], ds['dry_duration']
            )
            if batch_result is not None:
                ds['_sz_end_of_dry'] = batch_result['final_state_sz']
                print(f"  [{ds['label']}] SZ after {ds['dry_duration']}h batch:")
                for key, val in ds['_sz_end_of_dry'].items():
                    print(f"    {key} = {val:.3f} mg/L")
            else:
                print(f"  WARNING: Could not compute SZ end-of-dry for {ds['label']}")
                ds['_sz_end_of_dry'] = None

        self._sz_end_of_dry = self.all_datasets[0]['_sz_end_of_dry']

        return self.stage1_result

    def simulate_wet_phase_sz_only(self, k_arr_sz, flow_data, sz_inlet_concs,
                                    ic_sz, phase_info, N_tanks=3):
        try:
            start_time_s = phase_info['start_time'] * 3600
            end_time_s = phase_info['end_time'] * 3600
            duration_s = end_time_s - start_time_s
            t_eval = np.linspace(0, duration_s, int(max(100, duration_s / 36)))

            num_sp = 7

            y0_sz_tank = [ic_sz['COD'], 0.0, ic_sz['NH4_N'],
                          ic_sz['NO2_N'], ic_sz['NO3_N'], 0.0, ic_sz['O2']]
            y0 = np.array(y0_sz_tank * N_tanks, dtype=np.float64)

            C_in = np.array([sz_inlet_concs['COD'], 0.0,
                             sz_inlet_concs['NH4_N'], sz_inlet_concs['NO2_N'],
                             sz_inlet_concs['NO3_N'], 0.0,
                             sz_inlet_concs['O2']], dtype=np.float64)

            flow_mask = (flow_data['time'] >= start_time_s) & (flow_data['time'] <= end_time_s)
            phase_flow = flow_data[flow_mask].copy()
            if phase_flow.empty:
                return None
            phase_flow['local_time'] = phase_flow['time'] - start_time_s

            qpipe_interp = interp1d(phase_flow['local_time'].values,
                                    phase_flow['Qpipe'].values,
                                    kind='linear', bounds_error=False, fill_value=0.0)
            qfs_interp = interp1d(phase_flow['local_time'].values,
                                  phase_flow['Qfs'].values if 'Qfs' in phase_flow else phase_flow['Qpipe'].values,
                                  kind='linear', bounds_error=False, fill_value=0.0)
            vsz_interp = interp1d(phase_flow['local_time'].values,
                                  phase_flow['saturated_zone_volume_mL'].values
                                  if 'saturated_zone_volume_mL' in phase_flow
                                  else np.full(len(phase_flow), 100000.0),
                                  kind='linear', bounds_error=False, fill_value=100000.0)
            qpf_interp = interp1d(phase_flow['local_time'].values,
                                  phase_flow['Qpf'].values if 'Qpf' in phase_flow else phase_flow['Qpipe'].values,
                                  kind='linear', bounds_error=False, fill_value=0.0)

            def ode_wrapper(t, y):
                return sz_only_ode_wet_phase(
                    t, y, k_arr_sz,
                    self.KCODden, self.KIden, self.KOnit,
                    self.KI_anammox, self.K_NH4_anammox, self.K_NO2_anammox,
                    self.O2_sat_conc, self.k_La_saturated,   # this file names it k_La_saturated
                    C_in, float(qfs_interp(t)), float(vsz_interp(t)), N_tanks,
                    self.theta_s, self.water_saturation['saturated'],
                    self.anammox_o2_hill_n, self.KO_AOB, self.KO_NOB
                )

            try:
                solution = solve_ivp(ode_wrapper, t_span=(0, duration_s), y0=y0,
                                     method='BDF', t_eval=t_eval, rtol=1e-5, atol=1e-7)
            except Exception:
                solution = solve_ivp(ode_wrapper, t_span=(0, duration_s), y0=y0,
                                     method='Radau', t_eval=t_eval, rtol=1e-5, atol=1e-7)

            if not solution.success:
                return None

            last_tank_start = (N_tanks - 1) * num_sp
            n_t = len(solution.t)

            results_df = pd.DataFrame({
                'local_time_s': solution.t,
                'Q_pipe': np.array([qpipe_interp(t) for t in solution.t]),
                'Q_pf': np.array([qpf_interp(t) for t in solution.t]),
                'USZ_COD': np.full(n_t, sz_inlet_concs['COD']),
                'USZ_NH4_N': np.full(n_t, sz_inlet_concs['NH4_N']),
                'USZ_NO2_N': np.full(n_t, sz_inlet_concs['NO2_N']),
                'USZ_NO3_N': np.full(n_t, sz_inlet_concs['NO3_N']),
                'USZ_O2': np.full(n_t, sz_inlet_concs['O2']),
                'SZ_COD': solution.y[last_tank_start + 0],
                'SZ_NH4_N': solution.y[last_tank_start + 2],
                'SZ_NO2_N': solution.y[last_tank_start + 3],
                'SZ_NO3_N': solution.y[last_tank_start + 4],
                'SZ_O2': solution.y[last_tank_start + 6],
            })

            final_state = {
                'unsaturated': {
                    'COD': float(sz_inlet_concs['COD']),
                    'NH4_N': float(sz_inlet_concs['NH4_N']),
                    'NO2_N': float(sz_inlet_concs['NO2_N']),
                    'NO3_N': float(sz_inlet_concs['NO3_N']),
                    'O2': float(sz_inlet_concs['O2'])
                },
                'saturated': {
                    'COD': float(solution.y[last_tank_start + 0, -1]),
                    'NH4_N': float(solution.y[last_tank_start + 2, -1]),
                    'NO2_N': float(solution.y[last_tank_start + 3, -1]),
                    'NO3_N': float(solution.y[last_tank_start + 4, -1]),
                    'O2': float(solution.y[last_tank_start + 6, -1])
                }
            }

            return {'results': results_df, 'solution': solution, 'final_state': final_state}

        except Exception:
            return None

    def simulate_wet_phase(self, k_arr_usz, k_arr_sz, flow_data, inflow_concs,
                           initial_conditions, phase_info, N_tanks=3):
        try:
            start_time_s = phase_info['start_time'] * 3600
            end_time_s = phase_info['end_time'] * 3600
            duration_s = end_time_s - start_time_s
            t_eval = np.linspace(0, duration_s, int(max(100, duration_s / 36)))

            num_sp = 7
            ic_usz = initial_conditions['unsaturated']
            ic_sz = initial_conditions['saturated']

            y0_pond = [inflow_concs['COD'], 0.0, inflow_concs['NH4_N'],
                       inflow_concs['NO2_N'], inflow_concs['NO3_N'], 0.0, inflow_concs['O2']]
            y0_usz = [ic_usz['COD'], 0.0, ic_usz['NH4_N'],
                      ic_usz['NO2_N'], ic_usz['NO3_N'], 0.0, ic_usz['O2']]
            y0_sz = [ic_sz['COD'], 0.0, ic_sz['NH4_N'],
                     ic_sz['NO2_N'], ic_sz['NO3_N'], 0.0, ic_sz['O2']]

            y0 = np.array(y0_pond + y0_usz + y0_sz * N_tanks, dtype=np.float64)

            flow_mask = (flow_data['time'] >= start_time_s) & (flow_data['time'] <= end_time_s)
            phase_flow = flow_data[flow_mask].copy()
            if phase_flow.empty:
                return None

            phase_flow['local_time'] = phase_flow['time'] - start_time_s

            qpipe_interp = interp1d(phase_flow['local_time'].values, phase_flow['Qpipe'].values,
                                    kind='linear', bounds_error=False, fill_value=0.0)
            qpf_interp = interp1d(phase_flow['local_time'].values,
                                  phase_flow['Qpf'].values if 'Qpf' in phase_flow else phase_flow['Qpipe'].values,
                                  kind='linear', bounds_error=False, fill_value=0.0)
            qfs_interp = interp1d(phase_flow['local_time'].values,
                                  phase_flow['Qfs'].values if 'Qfs' in phase_flow else phase_flow['Qpipe'].values,
                                  kind='linear', bounds_error=False, fill_value=0.0)
            vpond_interp = interp1d(phase_flow['local_time'].values,
                                    phase_flow['ponding_volume_mL'].values if 'ponding_volume_mL' in phase_flow else np.full(len(phase_flow), 10000.0),
                                    kind='linear', bounds_error=False, fill_value=10000.0)
            vusz_interp = interp1d(phase_flow['local_time'].values,
                                   phase_flow['unsaturated_zone_volume_mL'].values if 'unsaturated_zone_volume_mL' in phase_flow else np.full(len(phase_flow), 50000.0),
                                   kind='linear', bounds_error=False, fill_value=50000.0)
            vsz_interp = interp1d(phase_flow['local_time'].values,
                                  phase_flow['saturated_zone_volume_mL'].values if 'saturated_zone_volume_mL' in phase_flow else np.full(len(phase_flow), 100000.0),
                                  kind='linear', bounds_error=False, fill_value=100000.0)

            inflow_arr = np.array([inflow_concs['COD'], 0.0, inflow_concs['NH4_N'],
                                   inflow_concs['NO2_N'], inflow_concs['NO3_N'], 0.0,
                                   inflow_concs['O2']], dtype=np.float64)

            def ode_wrapper(t, y):
                return anammox_ode_wet_phase_tanks_in_series(
                    t, y, k_arr_usz, k_arr_sz,
                    self.water_saturation['saturated'],
                    self.KCODden, self.KIden, self.KOnit,
                    self.KI_anammox, self.K_NH4_anammox, self.K_NO2_anammox,
                    self.O2_sat_conc, self.k_La_unsaturated, self.k_La_saturated,
                    self.theta_s, self.depth_factor,
                    inflow_arr, float(qpipe_interp(t)), float(qpf_interp(t)),
                    float(qfs_interp(t)), float(qpipe_interp(t)),
                    float(vpond_interp(t)), float(vusz_interp(t)),
                    float(vsz_interp(t)), N_tanks
                )

            try:
                solution = _robust_solve_ivp(ode_wrapper, t_span=(0, duration_s), y0=y0,
                                              t_eval=t_eval, rtol=1e-5, atol=1e-7)
            except Exception:
                return None

            if solution is None or not solution.success:
                return None

            usz_start = num_sp
            last_tank_start = 2 * num_sp + (N_tanks - 1) * num_sp

            results_df = pd.DataFrame({
                'local_time_s': solution.t,
                'Q_pipe': np.array([qpipe_interp(t) for t in solution.t]),
                'Q_pf': np.array([qpf_interp(t) for t in solution.t]),
                'USZ_COD': solution.y[usz_start + 0],
                'USZ_NH4_N': solution.y[usz_start + 2],
                'USZ_NO2_N': solution.y[usz_start + 3],
                'USZ_NO3_N': solution.y[usz_start + 4],
                'USZ_O2': solution.y[usz_start + 6],
                'SZ_COD': solution.y[last_tank_start + 0],
                'SZ_NH4_N': solution.y[last_tank_start + 2],
                'SZ_NO2_N': solution.y[last_tank_start + 3],
                'SZ_NO3_N': solution.y[last_tank_start + 4],
                'SZ_O2': solution.y[last_tank_start + 6],
            })

            final_state = {
                'unsaturated': {
                    'COD': float(solution.y[usz_start + 0, -1]),
                    'NH4_N': float(solution.y[usz_start + 2, -1]),
                    'NO2_N': float(solution.y[usz_start + 3, -1]),
                    'NO3_N': float(solution.y[usz_start + 4, -1]),
                    'O2': float(solution.y[usz_start + 6, -1])
                },
                'saturated': {
                    'COD': float(solution.y[last_tank_start + 0, -1]),
                    'NH4_N': float(solution.y[last_tank_start + 2, -1]),
                    'NO2_N': float(solution.y[last_tank_start + 3, -1]),
                    'NO3_N': float(solution.y[last_tank_start + 4, -1]),
                    'O2': float(solution.y[last_tank_start + 6, -1])
                }
            }

            return {'results': results_df, 'solution': solution, 'final_state': final_state}

        except Exception:
            return None

    def simulate_dry_phase(self, k_arr_usz, k_arr_sz, duration_hours, initial_conditions):
        try:
            ic_usz = initial_conditions['unsaturated']
            ic_sz = initial_conditions['saturated']

            usz_y0 = [ic_usz['COD'], 0.0, ic_usz['NH4_N'], ic_usz['NO2_N'],
                      ic_usz['NO3_N'], 0.0, ic_usz['O2']]
            sz_y0 = [ic_sz['COD'], 0.0, ic_sz['NH4_N'], ic_sz['NO2_N'],
                     ic_sz['NO3_N'], 0.0, ic_sz['O2']]

            initial_y0 = np.array(usz_y0 + sz_y0, dtype=np.float64)

            t_span_seconds = (0, duration_hours * 3600)
            t_eval = np.linspace(0, duration_hours * 3600, int(duration_hours * 10))

            def ode_wrapper(t, y):
                return anammox_ode_dry_phase(
                    t, y, k_arr_usz, k_arr_sz,
                    self.water_saturation['unsaturated'], self.water_saturation['saturated'],
                    self.KCODden, self.KIden, self.KOnit,
                    self.KI_anammox, self.K_NH4_anammox, self.K_NO2_anammox,
                    self.O2_sat_conc, self.k_La_unsaturated, self.k_La_saturated,
                    self.theta_s, self.depth_factor
                )

            try:
                solution = _robust_solve_ivp(ode_wrapper, t_span=t_span_seconds, y0=initial_y0,
                                              t_eval=t_eval, rtol=1e-6, atol=1e-8)
            except Exception:
                return None

            if solution is None or not solution.success:
                return None

            num_sp = 7
            return {
                'time_hours': solution.t / 3600,
                'unsaturated': {
                    'COD': solution.y[0], 'NH4_N': solution.y[2],
                    'NO2_N': solution.y[3], 'NO3_N': solution.y[4],
                    'N2_den': solution.y[5], 'O2': solution.y[6]
                },
                'saturated': {
                    'COD': solution.y[num_sp], 'NH4_N': solution.y[num_sp + 2],
                    'NO2_N': solution.y[num_sp + 3], 'NO3_N': solution.y[num_sp + 4],
                    'N2_den': solution.y[num_sp + 5], 'O2': solution.y[num_sp + 6]
                },
                'final_state': {
                    'unsaturated': {
                        'COD': float(solution.y[0, -1]), 'NH4_N': float(solution.y[2, -1]),
                        'NO2_N': float(solution.y[3, -1]), 'NO3_N': float(solution.y[4, -1]),
                        'O2': float(solution.y[6, -1])
                    },
                    'saturated': {
                        'COD': float(solution.y[num_sp, -1]),
                        'NH4_N': float(solution.y[num_sp + 2, -1]),
                        'NO2_N': float(solution.y[num_sp + 3, -1]),
                        'NO3_N': float(solution.y[num_sp + 4, -1]),
                        'O2': float(solution.y[num_sp + 6, -1])
                    }
                }
            }
        except Exception:
            return None

    def _spinup_usz_ics(self, k_arr_usz, k_arr_sz, flow_data, inflow, wet_phase, N_tanks,
                        max_cycles=None):
        if max_cycles is None:
            max_cycles = self.max_spinup_cycles_full

        inflow_cod = inflow.get('COD', self.default_cod_values['unsaturated'])
        inflow_o2 = inflow.get('O2', self.default_do_values['unsaturated'])

        if inflow_cod > 0:
            cal_inflow_cod = self.config.get('inflow', {}).get('COD', 50.0)
            cod_after_usz = self.default_cod_values['unsaturated'] * (inflow_cod / max(cal_inflow_cod, 1.0))
        else:
            cod_after_usz = 0.0

        current_usz_state = {
            'COD': cod_after_usz,
            'NH4_N': inflow['NH4_N'] * 0.5,
            'NO2_N': max(inflow.get('NO2_N', 0), 1.0),
            'NO3_N': max(inflow.get('NO3_N', 0), 3.0),
            'O2': inflow_o2
        }

        prev_nh4 = current_usz_state['NH4_N']
        prev_no2 = current_usz_state['NO2_N']
        prev_no3 = current_usz_state['NO3_N']

        converged = False
        n_cycles = 0
        eps = 1e-6

        for cycle in range(max_cycles):
            n_cycles += 1

            ic = {
                'unsaturated': current_usz_state,
                'saturated': self._sz_end_of_dry  # Fixed from Stage 1
            }

            wet_result = self.simulate_wet_phase(
                k_arr_usz, k_arr_sz, flow_data, inflow, ic, wet_phase, N_tanks
            )
            if wet_result is None:
                return None

            dry_result = self.simulate_dry_phase(
                k_arr_usz, k_arr_sz, self.dry_duration, wet_result['final_state']
            )
            if dry_result is None:
                return None

            dry_end_usz = dry_result['final_state']['unsaturated']

            new_nh4 = dry_end_usz['NH4_N']
            new_no2 = dry_end_usz['NO2_N']
            new_no3 = dry_end_usz['NO3_N']

            abs_tol = self.spinup_abs_tol
            rel_tol = self.spinup_convergence_tol

            diff_nh4 = abs(new_nh4 - prev_nh4)
            diff_no2 = abs(new_no2 - prev_no2)
            diff_no3 = abs(new_no3 - prev_no3)

            nh4_ok = (diff_nh4 < abs_tol) and (diff_nh4 / max(prev_nh4, eps) < rel_tol)
            no2_ok = (diff_no2 < abs_tol) and (diff_no2 / max(prev_no2, eps) < rel_tol)
            no3_ok = (diff_no3 < abs_tol) and (diff_no3 / max(prev_no3, eps) < rel_tol)

            if nh4_ok and no2_ok and no3_ok:
                converged = True

            current_usz_state = {
                'COD': dry_end_usz.get('COD', self.default_cod_values['unsaturated']),
                'NH4_N': new_nh4,
                'NO2_N': new_no2,
                'NO3_N': new_no3,
                'O2': dry_end_usz['O2']
            }

            prev_nh4 = new_nh4
            prev_no2 = new_no2
            prev_no3 = new_no3

            if converged:
                break

        return {
            'usz_ics': current_usz_state,
            'n_cycles': n_cycles,
            'converged': converged,
            'dry_end_state': dry_result['final_state']
        }

    def _spinup_both_zones_validation(self, k_arr_usz, k_arr_sz, flow_data, inflow,
                                       wet_phase, N_tanks, dry_duration,
                                       max_cycles=None):
        if max_cycles is None:
            max_cycles = self.max_spinup_cycles_full

        inflow_cod = inflow.get('COD', self.default_cod_values['unsaturated'])
        inflow_o2 = inflow.get('O2', self.default_do_values['unsaturated'])

        if inflow_cod > 0:
            cal_inflow_cod = self.config.get('inflow', {}).get('COD', 50.0)
            cod_after_usz = self.default_cod_values['unsaturated'] * (inflow_cod / max(cal_inflow_cod, 1.0))
        else:
            cod_after_usz = 0.0

        current_usz_state = {
            'COD':   cod_after_usz,
            'NH4_N': inflow['NH4_N'] * 0.5,
            'NO2_N': max(inflow.get('NO2_N', 0), 1.0),
            'NO3_N': max(inflow.get('NO3_N', 0), 3.0),
            'O2':    inflow_o2
        }
        current_sz_state = {
            'COD':   cod_after_usz * 0.5,
            'NH4_N': inflow['NH4_N'] * 0.3,
            'NO2_N': 0.2,
            'NO3_N': max(inflow.get('NO3_N', 0), 3.0),
            'O2':    0.5   # low — SZ is anoxic
        }

        prev_usz = (current_usz_state['NH4_N'], current_usz_state['NO2_N'], current_usz_state['NO3_N'])
        prev_sz  = (current_sz_state['NH4_N'],  current_sz_state['NO2_N'],  current_sz_state['NO3_N'])

        converged = False
        n_cycles = 0
        eps = 1e-6
        abs_tol = self.spinup_abs_tol
        rel_tol = self.spinup_convergence_tol

        saved_dry = self.dry_duration
        self.dry_duration = dry_duration

        dry_result = None
        try:
            for cycle in range(max_cycles):
                n_cycles += 1

                ic = {
                    'unsaturated': current_usz_state,
                    'saturated':   current_sz_state,
                }
                wet_result = self.simulate_wet_phase(
                    k_arr_usz, k_arr_sz, flow_data, inflow, ic, wet_phase, N_tanks
                )
                if wet_result is None:
                    return None

                dry_result = self.simulate_dry_phase(
                    k_arr_usz, k_arr_sz, dry_duration, wet_result['final_state']
                )
                if dry_result is None:
                    return None

                dry_end_usz = dry_result['final_state']['unsaturated']
                dry_end_sz  = dry_result['final_state']['saturated']

                new_usz = (dry_end_usz['NH4_N'], dry_end_usz['NO2_N'], dry_end_usz['NO3_N'])
                new_sz  = (dry_end_sz['NH4_N'],  dry_end_sz['NO2_N'],  dry_end_sz['NO3_N'])

                def _species_converged(prev, new):
                    for p, n in zip(prev, new):
                        d = abs(n - p)
                        if d >= abs_tol or d / max(abs(p), eps) >= rel_tol:
                            return False
                    return True

                if _species_converged(prev_usz, new_usz) and _species_converged(prev_sz, new_sz):
                    converged = True

                current_usz_state = {
                    'COD':   dry_end_usz.get('COD', self.default_cod_values['unsaturated']),
                    'NH4_N': new_usz[0], 'NO2_N': new_usz[1], 'NO3_N': new_usz[2],
                    'O2':    dry_end_usz['O2'],
                }
                current_sz_state = {
                    'COD':   dry_end_sz.get('COD', self.default_cod_values['unsaturated']),
                    'NH4_N': new_sz[0], 'NO2_N': new_sz[1], 'NO3_N': new_sz[2],
                    'O2':    dry_end_sz['O2'],
                }
                prev_usz, prev_sz = new_usz, new_sz

                if converged:
                    break
        finally:
            self.dry_duration = saved_dry

        if dry_result is None:
            return None

        return {
            'usz_ics':      current_usz_state,
            'sz_ics':       current_sz_state,
            'n_cycles':     n_cycles,
            'converged':    converged,
            'dry_end_state': dry_result['final_state'],
        }

    def stage2_log_likelihood(self, unit_params):
        physical = self.transform_stage2_params(unit_params)
        k_nit1_uns, k_nit2_uns, k_den1_uns, k_den2_uns, k_anammox_uns = physical[:5]

        k_arr_usz = self._build_k_arr_usz(k_nit1_uns, k_nit2_uns, k_den1_uns,
                                           k_den2_uns, k_anammox_uns)
        sz_params = self.stage1_result['best_params']
        k_arr_sz = self._build_k_arr_sz(*sz_params)

        flow_data = self.calibration_data['flow_data']
        inflow = self.calibration_data['inflow_concentrations']
        wet_phase = self.calibration_data['wet_phases'][0]
        N_tanks = self.calibration_data['N_tanks']

        total_log_lik = 0.0
        total_valid = 0

        for ds in self.all_datasets:
            if ds['_sz_end_of_dry'] is None:
                continue

            saved_sz_eod = self._sz_end_of_dry
            saved_dry = self.dry_duration
            self._sz_end_of_dry = ds['_sz_end_of_dry']
            self.dry_duration = ds['dry_duration']

            spinup = self._spinup_usz_ics(
                k_arr_usz, k_arr_sz, flow_data, inflow, wet_phase, N_tanks,
                max_cycles=self.max_spinup_cycles_mcmc
            )

            self._sz_end_of_dry = saved_sz_eod
            self.dry_duration = saved_dry

            if spinup is None:
                return -1e10

            usz_ics = spinup['usz_ics']
            for sp in ['NH4_N', 'NO2_N', 'NO3_N', 'O2']:
                if not np.isfinite(usz_ics[sp]):
                    return -1e10

            initial_conditions = {
                'unsaturated': usz_ics,
                'saturated': ds['_sz_end_of_dry']
            }

            wet_result = self.simulate_wet_phase(
                k_arr_usz, k_arr_sz, flow_data, inflow,
                initial_conditions, wet_phase, N_tanks
            )
            if wet_result is None:
                return -1e10

            emc = calculate_emc_both_zones(wet_result['results'])
            if emc is None:
                return -1e10

            exp_usz = ds['exp_data']['averages']['unsaturated']
            std_usz = ds['exp_data']['std']['unsaturated']

            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                model_val = emc['unsaturated'].get(sp)
                if model_val is None or not np.isfinite(model_val):
                    return -1e10
                exp_mean = exp_usz[sp]
                sigma = self._obs_sigma(sp, exp_mean, std_usz.get(sp))
                residual = (model_val - exp_mean) / sigma
                species_weight = self.stage2_usz_species_weights.get(sp, 1.0)
                total_log_lik += -0.5 * species_weight * (residual ** 2)
                total_valid += 1

            exp_sz = ds['exp_data']['averages']['saturated']
            std_sz = ds['exp_data']['std']['saturated']

            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                model_val = emc['saturated'].get(sp)
                if model_val is not None and np.isfinite(model_val):
                    sigma = self._obs_sigma(sp, exp_sz[sp], std_sz.get(sp))
                    residual = (model_val - exp_sz[sp]) / sigma
                    species_weight = self.stage2_sz_species_weights.get(sp, 0.3)
                    total_log_lik += -0.5 * species_weight * (residual ** 2)
                    total_valid += 1

            if not spinup['converged']:
                total_log_lik += -0.5

        return total_log_lik if total_valid > 0 else -1e10

    def run_stage2_mcmc(self, n_iterations=10000, burnin=2000):
        if self.stage1_result is None:
            print("ERROR: Stage 1 must be completed before Stage 2")
            return None

        if self._sz_end_of_dry is None:
            print("ERROR: SZ end-of-dry state not computed (Stage 1 issue)")
            return None

        sz_params = self.stage1_result['best_params']

        print(f"\n{'='*70}")
        print("STAGE 2: USZ KINETICS CALIBRATION (SPIN-UP USZ ICs)")
        print(f"{'='*70}")
        print(f"Method: Spin-up Wet→Dry cycles until cyclic steady state")
        print(f"  → USZ ICs derived from converged dry-end state (not calibrated)")
        print(f"  → Final wet EMC must match observed data")
        print(f"  → Max spin-up cycles (MCMC): {self.max_spinup_cycles_mcmc}")
        print(f"  → Max spin-up cycles (full): {self.max_spinup_cycles_full}")
        print(f"  → Convergence tolerance: {self.spinup_convergence_tol*100:.0f}% rel + {self.spinup_abs_tol} mg/L abs")
        print(f"Parameters: {self.n_stage2_params} total")
        print(f"  Kinetics: {', '.join(self.STAGE2_KINETIC_NAMES)}")
        print(f"\nFixed SZ kinetics from Stage 1:")
        for i, name in enumerate(self.STAGE1_PARAM_NAMES):
            print(f"  {name} = {sz_params[i]:.4f}")
        print(f"\nFixed SZ ICs from Stage 1 batch output:")
        for key, val in self._sz_end_of_dry.items():
            print(f"  {key} = {val:.3f} mg/L")
        print(f"\nIterations: {n_iterations}, Burnin: {burnin}")
        print(f"{'='*70}\n")

        n_params = self.n_stage2_params

        print("Searching for good starting point...")
        best_init_ll = -1e10
        best_init_params = None

        for nit_level in [0.05, 0.15, 0.30, 0.50]:
            for _ in range(50):
                trial = np.random.uniform(0.0, 1.0, size=n_params)
                trial[0] = nit_level  # k_nit1_uns — bias toward lower values
                trial[1] = nit_level  # k_nit2_uns — similar
                trial_ll = self.stage2_log_likelihood(trial)
                if np.isfinite(trial_ll) and trial_ll > best_init_ll:
                    best_init_ll = trial_ll
                    best_init_params = trial.copy()

        if best_init_params is None:
            for _ in range(200):
                current_params = np.random.uniform(0.0, 1.0, size=n_params)
                current_ll = self.stage2_log_likelihood(current_params)
                if np.isfinite(current_ll):
                    best_init_params = current_params
                    best_init_ll = current_ll
                    break

        if best_init_params is None:
            print("ERROR: Could not find valid starting point for Stage 2")
            return None

        current_params = best_init_params
        current_ll = best_init_ll
        phys_init = self.transform_stage2_params(current_params)
        print(f"  Best init: LL={current_ll:.3f}, k_nit1={phys_init[0]:.3f}, "
              f"k_nit2={phys_init[1]:.3f}, k_den1={phys_init[2]:.3f}")

        chain = np.zeros((n_iterations, n_params))
        ll_chain = np.zeros(n_iterations)
        proposal_widths = np.full(n_params, 0.05)
        n_accepted_per_param = np.zeros(n_params)
        n_proposed_per_param = np.zeros(n_params)

        print(f"Initial LL: {current_ll:.3f}")

        for i in tqdm(range(n_iterations), desc="Stage 2 MCMC"):
            for p_idx in range(n_params):
                proposal = current_params.copy()
                proposal[p_idx] += np.random.normal(0, proposal_widths[p_idx])
                proposal[p_idx] = np.clip(proposal[p_idx], 0.0, 1.0)
                n_proposed_per_param[p_idx] += 1

                proposal_ll = self.stage2_log_likelihood(proposal)

                if np.isfinite(proposal_ll):
                    log_alpha = proposal_ll - current_ll
                    if i < burnin / 2:
                        log_alpha /= 1.2

                    if np.log(np.random.rand()) < log_alpha:
                        current_params = proposal
                        current_ll = proposal_ll
                        n_accepted_per_param[p_idx] += 1

            chain[i] = current_params
            ll_chain[i] = current_ll

            if (i + 1) % 500 == 0:
                for p_idx in range(n_params):
                    if n_proposed_per_param[p_idx] > 0:
                        rate = n_accepted_per_param[p_idx] / n_proposed_per_param[p_idx]
                        if rate < 0.20:
                            proposal_widths[p_idx] *= 0.8
                        elif rate > 0.50:
                            proposal_widths[p_idx] *= 1.2
                        proposal_widths[p_idx] = np.clip(proposal_widths[p_idx], 0.005, 0.3)
                n_accepted_per_param[:] = 0
                n_proposed_per_param[:] = 0

            if (i + 1) % 1000 == 0:
                phys = self.transform_stage2_params(current_params)
                print(f"  Iter {i+1}: LL={current_ll:.3f}, "
                      f"k_nit1_uns={phys[0]:.3f}, k_den1_uns={phys[2]:.3f}, "
                      f"k_anx_uns={phys[4]:.3f}")

        n_unique = len(np.unique(chain[burnin:, 0]))
        acc_rate = n_unique / max(1, n_iterations - burnin)
        print(f"\nStage 2 MCMC Complete. Acceptance rate: {acc_rate:.3f}")

        post_burnin = chain[burnin::2]
        post_burnin_physical = np.zeros_like(post_burnin)
        for i, p in enumerate(post_burnin):
            post_burnin_physical[i] = self.transform_stage2_params(p)

        best_params = np.median(post_burnin_physical, axis=0)

        k_arr_usz_best = self._build_k_arr_usz(*best_params[:5])
        k_arr_sz_best = self._build_k_arr_sz(*sz_params)
        spinup_best = self._spinup_usz_ics(
            k_arr_usz_best, k_arr_sz_best,
            self.calibration_data['flow_data'],
            self.calibration_data['inflow_concentrations'],
            self.calibration_data['wet_phases'][0],
            self.calibration_data['N_tanks']
        )
        if spinup_best is not None:
            print(f"\n--- Spin-up derived USZ ICs (median params) ---")
            print(f"  Converged: {spinup_best['converged']} in {spinup_best['n_cycles']} cycles")
            for sp in ['NH4_N', 'NO2_N', 'NO3_N', 'O2']:
                print(f"  {sp} = {spinup_best['usz_ics'][sp]:.3f} mg/L")
            self._best_spinup_usz_ics = spinup_best['usz_ics']
        else:
            self._best_spinup_usz_ics = None

        print(f"\n--- Stage 2 Calibrated Parameters ---")
        for i, name in enumerate(self.STAGE2_PARAM_NAMES):
            vals = post_burnin_physical[:, i]
            print(f"  {name}: median={np.median(vals):.4f}, "
                  f"95%CI=[{np.percentile(vals, 2.5):.4f}, {np.percentile(vals, 97.5):.4f}]")

        k_nit1_upper = self.rate_distributions['nitritation']['range'][1]
        pct_near_upper = 100.0 * np.mean(post_burnin_physical[:, 0] > 0.95 * k_nit1_upper)
        if pct_near_upper > 20.0:
            print(f"  WARNING: {pct_near_upper:.1f}% of k_nit1_uns posterior samples are near the upper bound "
                  f"({k_nit1_upper:.2f}/day). Persistent high NH4 may require checking O2 transfer/DO data.")

        self.stage2_result = {
            'chain_physical': post_burnin_physical,
            'chain_unit': post_burnin,
            'll_chain': ll_chain,
            'acceptance_rate': acc_rate,
            'best_params': best_params
        }
        return self.stage2_result

    def get_combined_params(self):
        if self.stage1_result is None or self.stage2_result is None:
            return None
        sz = self.stage1_result['best_params']    # 5 SZ kinetics
        usz = self.stage2_result['best_params']    # 5 USZ kinetics

        return np.array([
            usz[0], sz[0],   # k_nit1_uns, k_nit1_sat
            usz[1], sz[1],   # k_nit2_uns, k_nit2_sat
            usz[2], sz[2],   # k_den1_uns, k_den1_sat
            usz[3], sz[3],   # k_den2_uns, k_den2_sat
            usz[4], sz[4],   # k_anammox_uns, k_anammox_sat
        ])

    def get_combined_chain(self):
        if self.stage1_result is None or self.stage2_result is None:
            return None

        sz_chain = self.stage1_result['chain_physical']   # (N, 5)
        usz_chain = self.stage2_result['chain_physical']   # (N, 5)

        n_samples = min(len(sz_chain), len(usz_chain))
        combined = np.zeros((n_samples, 10))

        for i in range(n_samples):
            sz = sz_chain[i % len(sz_chain)]
            usz = usz_chain[i % len(usz_chain)]
            combined[i] = [
                usz[0], sz[0],   # k_nit1
                usz[1], sz[1],   # k_nit2
                usz[2], sz[2],   # k_den1
                usz[3], sz[3],   # k_den2
                usz[4], sz[4],   # k_anammox
            ]

        return combined

    def run_ensemble_predictions(self, n_samples=200):
        if self.stage1_result is None or self.stage2_result is None:
            print("ERROR: Both stages must be completed")
            return None

        if not hasattr(self, 'calibration_data'):
            print("ERROR: Call setup_calibration first")
            return None

        sz_chain = self.stage1_result['chain_physical']
        usz_chain = self.stage2_result['chain_physical']

        n_sz = len(sz_chain)
        n_usz = len(usz_chain)
        n_total = min(n_sz, n_usz)

        if n_total < n_samples:
            sample_idx = np.arange(n_total)
        else:
            sample_idx = np.random.choice(n_total, n_samples, replace=False)

        emc_samples = {'unsaturated': {'NH4_N': [], 'NO2_N': [], 'NO3_N': []},
                       'saturated': {'NH4_N': [], 'NO2_N': [], 'NO3_N': []}}
        wet_results_list = []

        flow_data = self.calibration_data['flow_data']
        inflow = self.calibration_data['inflow_concentrations']
        wet_phase = self.calibration_data['wet_phases'][0]
        N_tanks = self.calibration_data['N_tanks']

        print(f"\nRunning ensemble predictions ({len(sample_idx)} samples)...")

        for idx in tqdm(sample_idx, desc="Ensemble"):
            sz = sz_chain[idx % n_sz]
            usz = usz_chain[idx % n_usz]

            batch_result = self.simulate_sz_batch(sz, self._sz_batch_ic, self.dry_duration)
            if batch_result is None:
                continue
            sz_ics = batch_result['final_state_sz']

            k_arr_usz = self._build_k_arr_usz(usz[0], usz[1], usz[2], usz[3], usz[4])
            k_arr_sz = self._build_k_arr_sz(*sz)

            saved_sz_eod = self._sz_end_of_dry
            self._sz_end_of_dry = sz_ics

            spinup = self._spinup_usz_ics(
                k_arr_usz, k_arr_sz, flow_data, inflow, wet_phase, N_tanks
            )
            self._sz_end_of_dry = saved_sz_eod  # Restore

            if spinup is None:
                continue

            initial_conditions = {
                'unsaturated': spinup['usz_ics'],
                'saturated': sz_ics
            }

            wet_result = self.simulate_wet_phase(
                k_arr_usz, k_arr_sz, flow_data, inflow,
                initial_conditions, wet_phase, N_tanks
            )
            if wet_result is None:
                continue

            emc = calculate_emc_both_zones(wet_result['results'])
            if emc is None:
                continue

            for zone in ['unsaturated', 'saturated']:
                for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                    val = emc[zone].get(sp)
                    if val is not None and np.isfinite(val):
                        emc_samples[zone][sp].append(val)

            wet_results_list.append(wet_result['results'])

        return {
            'emc_samples': emc_samples,
            'wet_results': wet_results_list,
            'n_successful': len(wet_results_list)
        }

    def run_ensemble_predictions_per_dataset(self, n_samples=200):
        if self.stage1_result is None or self.stage2_result is None:
            print("ERROR: Both MCMC stages must be completed first")
            return None

        sz_chain = self.stage1_result['chain_physical']
        usz_chain = self.stage2_result['chain_physical']
        n_total = min(len(sz_chain), len(usz_chain))
        if n_total < n_samples:
            sample_idx = np.arange(n_total)
        else:
            sample_idx = np.random.choice(n_total, n_samples, replace=False)

        flow_data = self.calibration_data['flow_data']
        inflow = self.calibration_data['inflow_concentrations']
        wet_phase = self.calibration_data['wet_phases'][0]
        N_tanks = self.calibration_data['N_tanks']

        results_per_ds = {}

        for ds in self.all_datasets:
            label = ds['label']
            print(f"\nEnsemble predictions for [{label}] ({len(sample_idx)} samples)...")

            emc_samples = {'unsaturated': {'NH4_N': [], 'NO2_N': [], 'NO3_N': []},
                           'saturated': {'NH4_N': [], 'NO2_N': [], 'NO3_N': []}}
            n_ok = 0

            for idx in tqdm(sample_idx, desc=f"Ensemble [{label}]"):
                sz = sz_chain[idx % len(sz_chain)]
                usz = usz_chain[idx % len(usz_chain)]

                batch_result = self.simulate_sz_batch(sz, ds['_sz_batch_ic'], ds['dry_duration'])
                if batch_result is None:
                    continue
                sz_ics = batch_result['final_state_sz']

                k_arr_usz = self._build_k_arr_usz(usz[0], usz[1], usz[2], usz[3], usz[4])
                k_arr_sz = self._build_k_arr_sz(*sz)

                saved_sz_eod = self._sz_end_of_dry
                saved_dry = self.dry_duration
                self._sz_end_of_dry = sz_ics
                self.dry_duration = ds['dry_duration']

                spinup = self._spinup_usz_ics(
                    k_arr_usz, k_arr_sz, flow_data, inflow, wet_phase, N_tanks
                )

                self._sz_end_of_dry = saved_sz_eod
                self.dry_duration = saved_dry

                if spinup is None:
                    continue

                initial_conditions = {
                    'unsaturated': spinup['usz_ics'],
                    'saturated': sz_ics
                }

                wet_result = self.simulate_wet_phase(
                    k_arr_usz, k_arr_sz, flow_data, inflow,
                    initial_conditions, wet_phase, N_tanks
                )
                if wet_result is None:
                    continue

                emc = calculate_emc_both_zones(wet_result['results'])
                if emc is None:
                    continue

                for zone in ['unsaturated', 'saturated']:
                    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                        val = emc[zone].get(sp)
                        if val is not None and np.isfinite(val):
                            emc_samples[zone][sp].append(val)
                n_ok += 1

            results_per_ds[label] = {
                'emc_samples': emc_samples,
                'n_successful': n_ok,
                'exp_data': ds['exp_data'],
                'dry_duration': ds['dry_duration']
            }
            print(f"  [{label}] {n_ok}/{len(sample_idx)} successful")

        return results_per_ds

    def simulate_wet_dry_wet(self, sz_params, usz_params):
        if not hasattr(self, 'calibration_data'):
            return None

        batch_result = self.simulate_sz_batch(sz_params, self._sz_batch_ic, self.dry_duration)
        if batch_result is None:
            return None
        sz_ics = batch_result['final_state_sz']

        k_arr_usz = self._build_k_arr_usz(usz_params[0], usz_params[1], usz_params[2],
                                           usz_params[3], usz_params[4])
        k_arr_sz = self._build_k_arr_sz(*sz_params)

        flow_data = self.calibration_data['flow_data']
        inflow = self.calibration_data['inflow_concentrations']
        wet_phase = self.calibration_data['wet_phases'][0]
        N_tanks = self.calibration_data['N_tanks']

        saved_sz_eod = self._sz_end_of_dry
        self._sz_end_of_dry = sz_ics

        spinup = self._spinup_usz_ics(
            k_arr_usz, k_arr_sz, flow_data, inflow, wet_phase, N_tanks
        )
        self._sz_end_of_dry = saved_sz_eod  # Restore

        if spinup is None:
            return None

        ic = {
            'unsaturated': spinup['usz_ics'],
            'saturated': sz_ics
        }

        wet1 = self.simulate_wet_phase(
            k_arr_usz, k_arr_sz, flow_data, inflow, ic, wet_phase, N_tanks
        )
        if wet1 is None:
            return None

        dry = self.simulate_dry_phase(
            k_arr_usz, k_arr_sz, self.dry_duration, wet1['final_state']
        )
        if dry is None:
            return None

        wet2 = self.simulate_wet_phase(
            k_arr_usz, k_arr_sz, flow_data, inflow, dry['final_state'], wet_phase, N_tanks
        )
        if wet2 is None:
            return None

        emc = calculate_emc_both_zones(wet2['results'])

        return {
            'wet1_result': wet1,
            'dry_result': dry,
            'wet2_result': wet2,
            'emc': emc
        }

    def run_visualization_ensemble(self, n_samples=1000):
        if self.stage1_result is None or self.stage2_result is None:
            return None

        sz_chain = self.stage1_result['chain_physical']
        usz_chain = self.stage2_result['chain_physical']
        n_total = min(len(sz_chain), len(usz_chain))

        if n_total < n_samples:
            sample_idx = np.arange(n_total)
        else:
            sample_idx = np.random.choice(n_total, n_samples, replace=False)

        wet1_results = []
        dry_results = []
        wet2_results = []

        print(f"\nRunning Wet1→Dry→Wet2 visualization ({len(sample_idx)} samples)...")

        for idx in tqdm(sample_idx, desc="Wet1→Dry→Wet2"):
            sz = sz_chain[idx % len(sz_chain)]
            usz = usz_chain[idx % len(usz_chain)]

            result = self.simulate_wet_dry_wet(sz, usz)
            if result:
                if result['wet1_result'] and 'results' in result['wet1_result']:
                    wet1_results.append(result['wet1_result']['results'])
                if result['dry_result']:
                    dry_results.append(result['dry_result'])
                if result['wet2_result'] and 'results' in result['wet2_result']:
                    wet2_results.append(result['wet2_result']['results'])

        return {
            'wet1_results': wet1_results,
            'dry_results': dry_results,
            'wet2_results': wet2_results,
            'n_successful': len(dry_results)
        }

    def run_dry_duration_sweep(self, dry_durations=None, n_samples=100,
                               prediction_inflow=None,
                               validation_mode=True,
                               compute_mass_balance=True,
                               mass_balance_hrts=(24.0, 48.0, 72.0)):
        if self.stage1_result is None or self.stage2_result is None:
            print("ERROR: Both calibration stages must be completed")
            return None

        if dry_durations is None:
            dry_durations = [6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 96]

        if prediction_inflow is None:
            prediction_inflow = self.calibration_data['inflow_concentrations']

        sz_chain = self.stage1_result['chain_physical']
        usz_chain = self.stage2_result['chain_physical']
        n_total = min(len(sz_chain), len(usz_chain))
        actual_n = min(n_samples, n_total)
        sample_idx = np.random.choice(n_total, actual_n, replace=False)

        flow_data = self.calibration_data['flow_data']
        wet_phase = self.calibration_data['wet_phases'][0]
        N_tanks = self.calibration_data['N_tanks']

        model_const = _extract_model_constants(self)
        mb_hrts_set = set(float(h) for h in mass_balance_hrts) if compute_mass_balance else set()

        print(f"\n{'='*70}")
        print("DRY-DURATION SWEEP — same kinetics, variable integration time")
        print(f"{'='*70}")
        print(f"Durations: {dry_durations} hours")
        print(f"Posterior samples per duration: {actual_n}")
        print(f"Inflow NH4-N: {prediction_inflow.get('NH4_N', 'N/A')} mg/L")
        if validation_mode:
            print(f"Mode: VALIDATION — modeled USZ EMC drives SZ (both zones spun up)")
        else:
            print(f"Mode: LEGACY — observed USZ EMC used as SZ batch IC (interpolated)")
        if compute_mass_balance:
            print(f"Mass balance computed for HRTs: {sorted(mb_hrts_set)} h")
            matched = [d for d in dry_durations if float(d) in mb_hrts_set]
            unmatched = [h for h in sorted(mb_hrts_set) if h not in {float(d) for d in dry_durations}]
            print(f"  HRTs in sweep that will be tracked: {matched}")
            if unmatched:
                print(f"  WARNING — mass-balance HRTs NOT in dry_durations: {unmatched}")
        print(f"{'='*70}\n")

        sweep_results = {
            'dry_durations': list(dry_durations),
            'inflow': prediction_inflow,
            'emc_results': {},
            'sz_batch_end': {},
            'n_successful': {},
            'validation_mode': validation_mode,
            'mass_balance_hrts': sorted(mb_hrts_set),
            'process_contributions': {},   # per-HRT aggregated % breakdowns
            'cumulative_contributions': {},# cumulative-in-time over the longest-HRT run
            'removal_efficiency': {},      # per-HRT ensemble removal %
            'zone_water_volumes_mL': {},   # {'V_usz_mean_mL','V_sz_mean_mL','source'}
        }

        _zone_profile = _compute_zone_volume_profile(flow_data, wet_phase)
        sweep_results['_zone_volume_profile'] = _zone_profile
        print(f"Zone water-volume profile from MPIRE flow file:")
        print(f"  V_usz  wet-phase mean  = {_zone_profile['V_usz_wet_mean_mL']:.2f} mL")
        print(f"  V_usz  dry (residual)  = {_zone_profile['V_usz_dry_mL']:.2f} mL  "
              f"[inter-event value, dominates reaction weighting]")
        print(f"  V_sz   mean            = {_zone_profile['V_sz_mean_mL']:.2f} mL")
        print(f"  T_wet (Qpipe>0.05)     = {_zone_profile['T_wet_s']:.0f} s "
              f"({_zone_profile['T_wet_s']/60:.2f} min)")

        for _dur in dry_durations:
            _T_wet = _zone_profile['T_wet_s']
            _T_dry = float(_dur) * 3600.0
            _T_tot = _T_wet + _T_dry
            if _T_tot > 0:
                _V_usz_eff = (_T_wet * _zone_profile['V_usz_wet_mean_mL']
                              + _T_dry * _zone_profile['V_usz_dry_mL']) / _T_tot
            else:
                _V_usz_eff = _zone_profile['V_usz_dry_mL']
            sweep_results['zone_water_volumes_mL'][float(_dur)] = {
                'V_usz_mean_mL':      _V_usz_eff,
                'V_sz_mean_mL':       _zone_profile['V_sz_mean_mL'],
                'V_usz_wet_mean_mL':  _zone_profile['V_usz_wet_mean_mL'],
                'V_usz_dry_mL':       _zone_profile['V_usz_dry_mL'],
                'T_wet_s':            _T_wet,
                'T_dry_s':            _T_dry,
                'source':             ('duration-weighted: (T_wet*V_usz_wet + '
                                       'T_dry*V_usz_dry) / (T_wet + T_dry)'),
            }
        if dry_durations:
            print(f"  Per-HRT effective V_usz (duration-weighted):")
            for _dur in sorted(dry_durations):
                _zv = sweep_results['zone_water_volumes_mL'][float(_dur)]
                print(f"    HRT={int(_dur):>3d}h: V_usz_eff = {_zv['V_usz_mean_mL']:6.2f} mL, "
                      f"V_sz = {_zv['V_sz_mean_mL']:6.2f} mL")

        def _blank_proc_accum():
            _keys = ['TN_pct_by_denitrification', 'TN_pct_by_anammox',
                     'NH4_pct_by_nitrification',  'NH4_pct_by_anammox',
                     'TN_mass_removed_mgL',           'NH4_mass_consumed_mgL',
                     'TN_mass_by_denitrification_mgL', 'TN_mass_by_anammox_mgL',
                     'NH4_mass_by_nitrification_mgL', 'NH4_mass_by_anammox_mgL',
                     'N2_mass_produced_mgN_per_L',
                     'N2_mass_by_denitrification_mgN_per_L', 'N2_mass_by_anammox_mgN_per_L',
                     'N2_pct_by_denitrification',     'N2_pct_by_anammox']
            return {
                'USZ': {k: [] for k in _keys},
                'SZ':  {k: [] for k in _keys},
            }

        longest_mb_hrt = max(mb_hrts_set) if mb_hrts_set else None
        cum_checkpoints = sorted(mb_hrts_set) if mb_hrts_set else []
        cum_proc_accum = {ckpt: _blank_proc_accum() for ckpt in cum_checkpoints} \
                          if compute_mass_balance else {}

        for dur in dry_durations:
            emc_dur = {'unsaturated': {'NH4_N': [], 'NO2_N': [], 'NO3_N': []},
                       'saturated':   {'NH4_N': [], 'NO2_N': [], 'NO3_N': []}}
            sz_end = {'NH4_N': [], 'NO2_N': [], 'NO3_N': []}
            n_ok = 0
            track_mb = compute_mass_balance and (float(dur) in mb_hrts_set)
            proc_accum = _blank_proc_accum() if track_mb else None

            if not validation_mode:
                ic_info = self._get_best_sz_batch_ic(dur, prediction_inflow)
                sz_batch_ic_dur = {
                    'NH4_N': ic_info['NH4_N'], 'NO2_N': ic_info['NO2_N'],
                    'NO3_N': ic_info['NO3_N'],
                    'COD': ic_info.get('COD', self.default_cod_values['unsaturated']),
                    'O2':  ic_info.get('O2',  self.default_do_values['unsaturated']),
                }

            for idx in sample_idx:
                sz_p  = sz_chain[idx % len(sz_chain)]
                usz_p = usz_chain[idx % len(usz_chain)]
                k_arr_usz = self._build_k_arr_usz(*usz_p)
                k_arr_sz  = self._build_k_arr_sz(*sz_p)

                if validation_mode:
                    spinup = self._spinup_both_zones_validation(
                        k_arr_usz, k_arr_sz, flow_data, prediction_inflow,
                        wet_phase, N_tanks, dry_duration=dur,
                        max_cycles=self.max_spinup_cycles_full
                    )
                    if spinup is None:
                        continue
                    final_usz_ic = spinup['usz_ics']
                    final_sz_ic  = spinup['sz_ics']
                    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                        sz_end[sp].append(final_sz_ic[sp])
                else:
                    batch = self.simulate_sz_batch(sz_p, sz_batch_ic_dur, dur)
                    if batch is None:
                        continue
                    final_sz_ic = batch['final_state_sz']
                    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                        sz_end[sp].append(final_sz_ic[sp])
                    saved_sz_eod = self._sz_end_of_dry
                    saved_dry = self.dry_duration
                    self._sz_end_of_dry = final_sz_ic
                    self.dry_duration = dur
                    usz_spin = self._spinup_usz_ics(
                        k_arr_usz, k_arr_sz, flow_data, prediction_inflow,
                        wet_phase, N_tanks, max_cycles=self.max_spinup_cycles_full
                    )
                    self._sz_end_of_dry = saved_sz_eod
                    self.dry_duration = saved_dry
                    if usz_spin is None:
                        continue
                    final_usz_ic = usz_spin['usz_ics']

                final_ic = {'unsaturated': final_usz_ic, 'saturated': final_sz_ic}
                wet_result = self.simulate_wet_phase(
                    k_arr_usz, k_arr_sz, flow_data, prediction_inflow,
                    final_ic, wet_phase, N_tanks
                )
                if wet_result is None:
                    continue

                emc = calculate_emc_both_zones(wet_result['results'])
                if emc is None:
                    continue
                for zone in ['unsaturated', 'saturated']:
                    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                        val = emc[zone].get(sp)
                        if val is not None and np.isfinite(val):
                            emc_dur[zone][sp].append(val)

                if track_mb:
                    dry_traj = self.simulate_dry_phase(
                        k_arr_usz, k_arr_sz, dur, wet_result['final_state']
                    )
                    wet_contrib = compute_process_contributions_wet(
                        wet_result, k_arr_usz, k_arr_sz, model_const, N_tanks)
                    dry_contrib = compute_process_contributions_dry(
                        dry_traj, k_arr_usz, k_arr_sz, model_const) if dry_traj else None
                    combined = _combine_integrated_rates(wet_contrib, dry_contrib)
                    summary = summarize_process_contributions(combined)
                    for zone in ['USZ', 'SZ']:
                        for k in proc_accum[zone]:
                            v = summary[zone].get(k)
                            if v is not None and np.isfinite(v):
                                proc_accum[zone][k].append(v)

                    if (longest_mb_hrt is not None
                        and float(dur) == float(longest_mb_hrt)
                        and dry_traj is not None):
                        for ckpt in cum_checkpoints:
                            dry_partial = compute_process_contributions_dry_partial(
                                dry_traj, k_arr_usz, k_arr_sz, model_const, ckpt)
                            if dry_partial is None:
                                continue
                            combined_c = _combine_integrated_rates(
                                wet_contrib, dry_partial)
                            summary_c = summarize_process_contributions(combined_c)
                            for zone in ['USZ', 'SZ']:
                                for k in cum_proc_accum[ckpt][zone]:
                                    v = summary_c[zone].get(k)
                                    if v is not None and np.isfinite(v):
                                        cum_proc_accum[ckpt][zone][k].append(v)

                n_ok += 1

            sweep_results['emc_results'][dur] = emc_dur
            sweep_results['sz_batch_end'][dur] = sz_end
            sweep_results['n_successful'][dur] = n_ok

            if track_mb and n_ok > 0:
                mb_summary = {}
                for zone in ['USZ', 'SZ']:
                    mb_summary[zone] = {}
                    for k, vals in proc_accum[zone].items():
                        if vals:
                            mb_summary[zone][k] = {
                                'median': float(np.median(vals)),
                                'q05':    float(np.percentile(vals, 5)),
                                'q95':    float(np.percentile(vals, 95)),
                                'q25':    float(np.percentile(vals, 25)),
                                'q75':    float(np.percentile(vals, 75)),
                                'n':      len(vals),
                            }
                        else:
                            mb_summary[zone][k] = {'median': float('nan'),
                                                   'q05': float('nan'),
                                                   'q95': float('nan'),
                                                   'q25': float('nan'),
                                                   'q75': float('nan'), 'n': 0}
                sweep_results['process_contributions'][dur] = mb_summary

                usz_emc_med = {sp: float(np.median(emc_dur['unsaturated'][sp]))
                               for sp in ['NH4_N', 'NO2_N', 'NO3_N']
                               if emc_dur['unsaturated'][sp]}
                sz_emc_med = {sp: float(np.median(emc_dur['saturated'][sp]))
                              for sp in ['NH4_N', 'NO2_N', 'NO3_N']
                              if emc_dur['saturated'][sp]}
                if usz_emc_med and sz_emc_med:
                    sweep_results['removal_efficiency'][dur] = \
                        compute_removal_efficiency(prediction_inflow, usz_emc_med, sz_emc_med)

            def _med(vs):
                return float(np.median(vs)) if vs else float('nan')
            line = (f"  {dur:5.0f}h: {n_ok}/{actual_n} ok | "
                    f"USZ NH4={_med(emc_dur['unsaturated']['NH4_N']):6.2f}  "
                    f"NO2={_med(emc_dur['unsaturated']['NO2_N']):6.3f}  "
                    f"NO3={_med(emc_dur['unsaturated']['NO3_N']):6.2f} | "
                    f"SZ NH4={_med(emc_dur['saturated']['NH4_N']):6.2f}  "
                    f"NO2={_med(emc_dur['saturated']['NO2_N']):6.3f}  "
                    f"NO3={_med(emc_dur['saturated']['NO3_N']):6.2f} mg/L")
            if track_mb and dur in sweep_results['process_contributions']:
                mb = sweep_results['process_contributions'][dur]
                line += (f"  [SZ: {mb['SZ']['TN_pct_by_anammox']['median']:4.1f}% TN→AMX, "
                         f"{mb['SZ']['TN_pct_by_denitrification']['median']:4.1f}% TN→DEN]")
            elif compute_mass_balance and not track_mb:
                line += f"  [MB: HRT not in {sorted(mb_hrts_set)}]"
            elif track_mb and n_ok == 0:
                line += f"  [MB: skipped — 0 successful samples]"
            elif track_mb:
                line += f"  [MB: tracked but no data aggregated]"
            print(line)

        if compute_mass_balance and cum_proc_accum:
            for ckpt, accum in cum_proc_accum.items():
                if not any(accum[z][k] for z in ('USZ', 'SZ') for k in accum[z]):
                    continue
                ck_summary = {}
                for zone in ['USZ', 'SZ']:
                    ck_summary[zone] = {}
                    for k, vals in accum[zone].items():
                        if vals:
                            ck_summary[zone][k] = {
                                'median': float(np.median(vals)),
                                'q05':    float(np.percentile(vals, 5)),
                                'q95':    float(np.percentile(vals, 95)),
                                'q25':    float(np.percentile(vals, 25)),
                                'q75':    float(np.percentile(vals, 75)),
                                'n':      len(vals),
                            }
                        else:
                            ck_summary[zone][k] = {'median': float('nan'),
                                                   'q05': float('nan'),
                                                   'q95': float('nan'),
                                                   'q25': float('nan'),
                                                   'q75': float('nan'), 'n': 0}
                sweep_results['cumulative_contributions'][ckpt] = ck_summary
            if sweep_results['cumulative_contributions']:
                print(f"Cumulative contributions computed at checkpoints "
                      f"(dry-phase hours): {sorted(sweep_results['cumulative_contributions'].keys())}")

        print(f"\nSweep complete.")
        return sweep_results

    def run_consistency_check(self):
        if self.stage1_result is None or self.stage2_result is None:
            print("ERROR: Both stages must be completed")
            return

        sz = self.stage1_result['best_params']
        usz = self.stage2_result['best_params']

        print(f"\n{'='*70}")
        print("CONSISTENCY CHECK: Spin-Up USZ ICs + EMC Fit")
        print(f"{'='*70}")

        batch_result = self.simulate_sz_batch(sz, self._sz_batch_ic, self.dry_duration)
        if batch_result is None:
            print("ERROR: SZ batch failed")
            return
        sz_ics = batch_result['final_state_sz']

        k_arr_usz = self._build_k_arr_usz(usz[0], usz[1], usz[2], usz[3], usz[4])
        k_arr_sz = self._build_k_arr_sz(*sz)

        flow_data = self.calibration_data['flow_data']
        inflow = self.calibration_data['inflow_concentrations']
        wet_phase = self.calibration_data['wet_phases'][0]
        N_tanks = self.calibration_data['N_tanks']

        saved_sz_eod = self._sz_end_of_dry
        self._sz_end_of_dry = sz_ics

        spinup = self._spinup_usz_ics(
            k_arr_usz, k_arr_sz, flow_data, inflow, wet_phase, N_tanks
        )
        self._sz_end_of_dry = saved_sz_eod  # Restore

        if spinup is None:
            print("ERROR: Spin-up failed for consistency check")
            return

        print(f"\n--- Spin-Up Derived USZ ICs ---")
        print(f"Converged: {spinup['converged']} in {spinup['n_cycles']} cycles")
        for sp in ['NH4_N', 'NO2_N', 'NO3_N', 'O2']:
            print(f"  {sp} = {spinup['usz_ics'][sp]:.3f} mg/L")

        ic = {
            'unsaturated': spinup['usz_ics'],
            'saturated': sz_ics
        }

        wet_result = self.simulate_wet_phase(
            k_arr_usz, k_arr_sz, flow_data, inflow, ic, wet_phase, N_tanks
        )
        if wet_result is None:
            print("ERROR: Wet phase failed")
            return

        emc = calculate_emc_both_zones(wet_result['results'])
        if emc is None:
            print("ERROR: EMC calculation failed")
            return

        print(f"\n--- EMC Fit (median params) ---")
        print(f"{'Species':<12} {'Zone':<6} {'Predicted':>10} {'Observed':>10} {'Error%':>8}")
        print("-" * 50)

        for zone in ['unsaturated', 'saturated']:
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                pred = emc[zone].get(sp, float('nan'))
                obs = self.exp_data['averages'][zone][sp]
                err = 100 * abs(pred - obs) / max(obs, 0.001)
                zone_short = 'USZ' if zone == 'unsaturated' else 'SZ'
                print(f"{sp:<12} {zone_short:<6} {pred:>10.3f} {obs:>10.3f} {err:>7.1f}%")

        dry_result = self.simulate_dry_phase(
            k_arr_usz, k_arr_sz, self.dry_duration, wet_result['final_state']
        )
        if dry_result is None:
            print("\nERROR: Dry phase failed for consistency check")
            return

        dry_end_usz = dry_result['final_state']['unsaturated']

        print(f"\n--- Cyclic Consistency: Spin-Up IC vs Wet→Dry End USZ ---")
        print(f"{'Species':<12} {'SpinUp IC':>10} {'Dry-End':>10} {'Diff%':>8}")
        print("-" * 45)

        for sp in ['NH4_N', 'NO2_N', 'NO3_N', 'O2']:
            ic_val = spinup['usz_ics'][sp]
            dry_val = dry_end_usz[sp]
            diff_pct = 100 * abs(dry_val - ic_val) / max(ic_val, 0.001)
            status = "OK" if diff_pct < 15 else "WARN" if diff_pct < 30 else "POOR"
            print(f"{sp:<12} {ic_val:>10.3f} {dry_val:>10.3f} {diff_pct:>7.1f}%  [{status}]")

    def evaluate_for_sensitivity(self, param_vector_10):
        if not hasattr(self, 'calibration_data'):
            return None

        sz_params = np.array([param_vector_10[1], param_vector_10[3],
                              param_vector_10[5], param_vector_10[7],
                              param_vector_10[9]])
        usz_kinetics = np.array([param_vector_10[0], param_vector_10[2],
                                 param_vector_10[4], param_vector_10[6],
                                 param_vector_10[8]])

        batch_result = self.simulate_sz_batch(sz_params, self._sz_batch_ic, self.dry_duration)
        if batch_result is None:
            return None
        sz_ics = batch_result['final_state_sz']

        k_arr_usz = self._build_k_arr_usz(*usz_kinetics)
        k_arr_sz = self._build_k_arr_sz(*sz_params)

        flow_data = self.calibration_data['flow_data']
        inflow = self.calibration_data['inflow_concentrations']
        wet_phase = self.calibration_data['wet_phases'][0]
        N_tanks = self.calibration_data['N_tanks']

        saved_sz_eod = self._sz_end_of_dry
        self._sz_end_of_dry = sz_ics

        spinup = self._spinup_usz_ics(
            k_arr_usz, k_arr_sz, flow_data, inflow, wet_phase, N_tanks,
            max_cycles=self.max_spinup_cycles_mcmc
        )
        self._sz_end_of_dry = saved_sz_eod  # Restore

        if spinup is None:
            return None

        initial_conditions = {
            'unsaturated': spinup['usz_ics'],
            'saturated': sz_ics
        }

        wet_result = self.simulate_wet_phase(
            k_arr_usz, k_arr_sz, flow_data, inflow,
            initial_conditions, wet_phase, N_tanks
        )
        if wet_result is None:
            return None

        emc = calculate_emc_both_zones(wet_result['results'])
        if emc is None:
            return None

        out = {}
        for zone, prefix in [('unsaturated', 'USZ'), ('saturated', 'SZ')]:
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                val = emc[zone].get(sp)
                if val is not None and np.isfinite(val):
                    out[f'{prefix}_{sp}'] = val
                else:
                    return None
        return out

    def get_sensitivity_bounds(self):
        names = list(self.ALL_PARAM_NAMES)
        bounds = []
        kinetic_ranges = {
            'k_nit1_uns': (0.01, 2.4),  'k_nit1_sat': (0.01, 2.4),
            'k_nit2_uns': (0.01, 2.4), 'k_nit2_sat': (0.01, 2.4),
            'k_den1_uns': (0.05, 5.0), 'k_den1_sat': (0.05, 5.0),
            'k_den2_uns': (0.05, 5.0), 'k_den2_sat': (0.05, 5.0),
            'k_anammox_uns': (0.05, 1.6), 'k_anammox_sat': (0.05, 1.6),
        }
        for n in names:
            if n in kinetic_ranges:
                bounds.append(kinetic_ranges[n])
            else:
                bounds.append((0.01, 3.0))  # fallback
        return names, bounds

POSTERIOR_PARAM_DISPLAY_NAMES = {
    'k_nit1_uns': 'k_nit1_USZ', 'k_nit1_sat': 'k_nit1_SZ',
    'k_nit2_uns': 'k_nit2_USZ', 'k_nit2_sat': 'k_nit2_SZ',
    'k_den1_uns': 'k_den1_USZ', 'k_den1_sat': 'k_den1_SZ',
    'k_den2_uns': 'k_den2_USZ', 'k_den2_sat': 'k_den2_SZ',
    'k_anammox_uns': 'k_anx_USZ', 'k_anammox_sat': 'k_anx_SZ',
}

POSTERIOR_PARAM_BOUNDS = {
    'k_nit1_uns': (0.01, 2.4),  'k_nit1_sat': (0.01, 2.4),
    'k_nit2_uns': (0.01, 2.4),  'k_nit2_sat': (0.01, 2.4),
    'k_den1_uns': (0.05, 5.0),  'k_den1_sat': (0.05, 5.0),  # prior range (0.05, 5.0)
    'k_den2_uns': (0.05, 5.0),  'k_den2_sat': (0.05, 5.0),  # prior range (0.05, 5.0)
    'k_anammox_uns': (0.05, 1.6), 'k_anammox_sat': (0.05, 1.6),  # LOGIC FIX: was (0.05, 1.5), conflicting with the MCMC prior (0.05, 1.6)
}

def get_posterior_display_name(param_name):
    return POSTERIOR_PARAM_DISPLAY_NAMES.get(param_name, param_name)

def get_parameter_zone(param_name):
    name_lower = param_name.lower()
    if '_sat' in name_lower or name_lower.endswith('_sz') or '_sz_' in name_lower:
        return 'SZ'
    if '_uns' in name_lower or name_lower.endswith('_usz') or '_usz_' in name_lower:
        return 'USZ'
    return 'Other'

def create_thesis_matrix_plot(samples, param_names, log_likelihoods=None,
                              title="MCMC Posterior Matrix Plot",
                              output_path=None, figsize_per_param=2.0):
    from matplotlib.ticker import MaxNLocator

    data_matrix = samples.copy()
    n_vars = len(param_names)

    valid_mask = np.ones(len(data_matrix), dtype=bool)
    for i in range(n_vars):
        valid_mask &= (data_matrix[:, i] > 0)
    data_matrix_filtered = data_matrix[valid_mask]

    if len(data_matrix_filtered) < 10:
        print(f"WARNING: Only {len(data_matrix_filtered)} valid samples. Skipping plot.")
        return None, None, None

    corr_matrix = np.corrcoef(data_matrix_filtered.T)

    max_plot_samples = 500
    if len(data_matrix_filtered) > max_plot_samples:
        idx = np.random.choice(len(data_matrix_filtered), max_plot_samples, replace=False)
        plot_data = data_matrix_filtered[idx, :]
    else:
        plot_data = data_matrix_filtered

    fig, axes = plt.subplots(n_vars, n_vars,
                             figsize=(figsize_per_param * n_vars, figsize_per_param * n_vars))
    scatter_color, hist_color, kde_color, median_color = '#1f77b4', '#2ca02c', 'black', 'red'
    display_names = [get_posterior_display_name(name) for name in param_names]

    axis_limits = []
    for i, name in enumerate(param_names):
        data_col = data_matrix_filtered[:, i]
        dmin, dmax = np.min(data_col), np.max(data_col)
        padding = (dmax - dmin) * 0.10
        lim_min = max(0, dmin - padding)
        lim_max = dmax + padding
        if name in POSTERIOR_PARAM_BOUNDS:
            upper_cap = POSTERIOR_PARAM_BOUNDS[name][1]
            if lim_max > upper_cap:
                lim_max = upper_cap
        axis_limits.append((lim_min, lim_max))

    for i in range(n_vars):
        for j in range(n_vars):
            ax = axes[i, j]
            xlim = axis_limits[j]
            ylim = axis_limits[i]

            if i == j:
                hist_data = plot_data[:, i]
                if len(hist_data) > 0:
                    hist_data_clipped = hist_data[(hist_data >= xlim[0]) & (hist_data <= xlim[1])]
                    if len(hist_data_clipped) > 0:
                        ax.hist(hist_data_clipped, bins=25, range=xlim,
                                density=True, color=hist_color, edgecolor='white',
                                linewidth=0.5, alpha=0.7)
                        try:
                            kde = gaussian_kde(hist_data_clipped, bw_method='scott')
                            x_kde = np.linspace(xlim[0], xlim[1], 200)
                            ax.plot(x_kde, kde(x_kde), color=kde_color, linewidth=1.5)
                        except Exception:
                            pass
                        ax.axvline(np.median(hist_data), color=median_color, linestyle='--', linewidth=1.5)
                ax.set_xlim(xlim)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            elif i > j:
                ax.scatter(plot_data[:, j], plot_data[:, i], s=8, alpha=0.5,
                           color=scatter_color, edgecolors='none')
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
            else:
                ax.scatter(plot_data[:, j], plot_data[:, i], s=8, alpha=0.5,
                           color=scatter_color, edgecolors='none')
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)

            if i == n_vars - 1:
                ax.set_xlabel(display_names[j], fontsize=9, fontweight='bold')
            else:
                ax.set_xticklabels([])
            if j == 0:
                if i == j:
                    ax.set_ylabel('Density', fontsize=8)
                else:
                    ax.set_ylabel(display_names[i], fontsize=9, fontweight='bold')
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if output_path:
        apply_bold_ticks(plt.gcf())
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {os.path.basename(output_path)}")
    plt.close()

    return fig, corr_matrix, param_names

def create_zone_specific_matrix_plots(samples, param_names, output_dir):
    results = {}
    os.makedirs(output_dir, exist_ok=True)

    usz_indices, sz_indices = [], []
    usz_names, sz_names = [], []

    for i, name in enumerate(param_names):
        zone = get_parameter_zone(name)
        if zone == 'USZ':
            usz_indices.append(i)
            usz_names.append(name)
        elif zone == 'SZ':
            sz_indices.append(i)
            sz_names.append(name)

    print(f"\n   Rate Constant Zone Classification:")
    for name in param_names:
        print(f"      {name} -> {get_parameter_zone(name)}")

    if len(usz_indices) >= 2:
        print(f"\n   Creating UNSATURATED ZONE matrix plot ({len(usz_names)} rate params)...")
        usz_samples = samples[:, usz_indices]
        result = create_thesis_matrix_plot(
            usz_samples, usz_names, None,
            title="MCMC Posterior - USZ Rate Constants",
            output_path=os.path.join(output_dir, "matrix_plot_USZ.png")
        )
        if result[0] is not None:
            results['USZ'] = {'names': result[2], 'corr_matrix': result[1]}

    if len(sz_indices) >= 2:
        print(f"\n   Creating SATURATED ZONE matrix plot ({len(sz_names)} rate params)...")
        sz_samples = samples[:, sz_indices]
        result = create_thesis_matrix_plot(
            sz_samples, sz_names, None,
            title="MCMC Posterior - SZ Rate Constants",
            output_path=os.path.join(output_dir, "matrix_plot_SZ.png")
        )
        if result[0] is not None:
            results['SZ'] = {'names': result[2], 'corr_matrix': result[1]}

    if len(param_names) >= 2:
        print(f"\n   Creating COMBINED matrix plot ({len(param_names)} rate params)...")
        result = create_thesis_matrix_plot(
            samples, param_names, None,
            title="MCMC Posterior - ALL Rate Constants",
            output_path=os.path.join(output_dir, "matrix_plot_COMBINED.png")
        )
        if result[0] is not None:
            results['COMBINED'] = {'names': result[2], 'corr_matrix': result[1]}

    return results

def generate_mcmc_posterior_plots(model, output_dir):
    combined_chain = model.get_combined_chain()
    if combined_chain is None or len(combined_chain) == 0:
        print("WARNING: No combined chain for posterior plots.")
        return None

    print("\n" + "=" * 60)
    print("GENERATING MCMC POSTERIOR MATRIX PLOTS (Rate Constants Only)")
    print("=" * 60)

    rate_samples = combined_chain[:, :10]
    rate_names = [
        'k_nit1_uns', 'k_nit1_sat',
        'k_nit2_uns', 'k_nit2_sat',
        'k_den1_uns', 'k_den1_sat',
        'k_den2_uns', 'k_den2_sat',
        'k_anammox_uns', 'k_anammox_sat'
    ]

    print(f"   Total posterior samples: {len(rate_samples)}")
    print(f"   Rate constant parameters: {len(rate_names)}")

    results = create_zone_specific_matrix_plots(rate_samples, rate_names, output_dir)
    return results

def plot_calibration_fit(ensemble_result, exp_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    species = ['NH4_N', 'NO2_N', 'NO3_N']
    species_titles = {'NH4_N': 'NH4-N', 'NO2_N': 'NO2-N', 'NO3_N': 'NO3-N'}
    zones = ['unsaturated', 'saturated']
    zone_colors = {'unsaturated': '#2E7D32', 'saturated': '#1976D2'}

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for row, zone in enumerate(zones):
        for col, sp in enumerate(species):
            ax = axes[row, col]
            exp_mean = exp_data['averages'][zone][sp]
            exp_std = exp_data['std'][zone][sp]
            model_vals = ensemble_result['emc_samples'][zone][sp]

            if model_vals:
                model_mean = np.mean(model_vals)
                model_ci_low = np.percentile(model_vals, 2.5)
                model_ci_high = np.percentile(model_vals, 97.5)

                x = [0, 1]
                ax.bar(x[0], exp_mean, yerr=exp_std, capsize=10, color='gray',
                       alpha=0.7, label='Experimental')
                ax.bar(x[1], model_mean, yerr=[[model_mean - model_ci_low],
                       [model_ci_high - model_mean]], capsize=10,
                       color=zone_colors[zone], alpha=0.7, label='Model (95% CI)')

                error_pct = 100 * abs(model_mean - exp_mean) / max(exp_mean, 0.001)
                ax.text(0.5, 0.95, f'Error: {error_pct:.1f}%', transform=ax.transAxes,
                       ha='center', va='top', fontsize=10,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

                ax.set_xticks(x)
                ax.set_xticklabels(['Experimental', 'Model'])
                max_y = max(exp_mean + exp_std, model_ci_high) * 1.25
                if sp == 'NH4_N' and zone in NH4_YLIM:
                    max_y = min(max_y, NH4_YLIM[zone])
                ax.set_ylim(0, max_y)

            ax.set_ylabel('Concentration (mg/L)')
            ax.set_title(f'{zone.upper()}: {species_titles[sp]}')
            ax.legend(loc='upper right', fontsize=8)

    plt.suptitle('HYBRID CALIBRATION FIT: Model vs Experimental EMC\n'
                 '(Error bars show 95% CI from MCMC posterior)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'calibration_fit.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: calibration_fit.png")

def plot_ensemble_boxplot_scatter(ensemble_result, exp_data, output_dir,
                                  dry_label='48h'):
    from matplotlib.patches import Patch
    os.makedirs(output_dir, exist_ok=True)

    species_list   = ['NH4_N', 'NO2_N', 'NO3_N']
    species_titles = {
        'NH4_N': r'NH$_4$-N',
        'NO2_N': r'NO$_2$-N',
        'NO3_N': r'NO$_3$-N',
    }
    zones       = ['unsaturated', 'saturated']
    zone_labels = {'unsaturated': 'USZ', 'saturated': 'SZ'}

    sp_colors = {
        'NH4_N': {'box': '#4A90D9', 'box_face': '#A8CCE8', 'scatter': '#1565C0'},
        'NO2_N': {'box': '#E88C30', 'box_face': '#F5CDA0', 'scatter': '#E65100'},
        'NO3_N': {'box': '#4CAF50', 'box_face': '#A5D6A7', 'scatter': '#2E7D32'},
    }

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    for row, zone in enumerate(zones):
        for col, sp in enumerate(species_list):
            ax  = axes[row, col]
            clr = sp_colors[sp]

            model_vals      = np.array(ensemble_result['emc_samples'][zone][sp])
            exp_individuals = [dp[zone][sp] for dp in exp_data['raw_data']]
            exp_mean        = exp_data['averages'][zone][sp]

            if len(model_vals) > 0:
                ax.boxplot(
                    model_vals,
                    positions=[1], widths=0.5,
                    patch_artist=True,
                    whis=[5, 95],
                    showfliers=False,
                    zorder=2,
                    medianprops  =dict(color='black', linewidth=2),
                    boxprops     =dict(facecolor=clr['box_face'],
                                       edgecolor=clr['box'], linewidth=1.4),
                    whiskerprops =dict(color=clr['box'], linewidth=1.4),
                    capprops     =dict(color=clr['box'], linewidth=1.4),
                )

            if exp_individuals:
                jitter = np.random.default_rng(42).uniform(
                    -0.18, 0.18, size=len(exp_individuals))
                ax.scatter(
                    1.0 + jitter, exp_individuals,
                    s=40, facecolors='none', edgecolors=clr['scatter'],
                    linewidths=1.2, zorder=3, label='Experimental',
                )

            ax.axhline(exp_mean, color=clr['scatter'], linestyle='--',
                       linewidth=1.6, zorder=1, label='Experimental mean')

            ax.set_xticks([1])
            ax.set_xticklabels([dry_label])
            ax.set_ylim(bottom=0)
            if sp == 'NH4_N' and zone in NH4_YLIM:
                ax.set_ylim(0, NH4_YLIM[zone])
            ax.set_ylabel(f'{zone_labels[zone]} \u2014 Concentration (mg/L)')

            if row == 0:
                ax.set_title(species_titles[sp], fontsize=13, fontweight='bold')

            handles, _ = ax.get_legend_handles_labels()
            box_patch  = Patch(facecolor=clr['box_face'], edgecolor=clr['box'],
                               linewidth=1.2, label='Model (5\u201395% CI)')
            ax.legend(handles=[box_patch] + handles, loc='upper right',
                      fontsize=7, framealpha=0.85)

    fig.suptitle(
        f'Model Ensemble Predictions vs Experimental Observations\n'
        f'({dry_label} dry period, 5\u201395% CI from MCMC posterior)',
        fontsize=14, fontweight='bold',
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    apply_bold_ticks(fig)
    plt.savefig(os.path.join(output_dir, 'ensemble_boxplot_scatter.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: ensemble_boxplot_scatter.png")

def plot_1to1_comparison(ensemble_result, exp_data, output_dir):
    results_per_ds = {
        'primary': {
            'emc_samples': ensemble_result['emc_samples'],
            'n_successful': ensemble_result['n_successful'],
            'exp_data': exp_data,
            'dry_duration': 48.0
        }
    }
    plot_1to1_comparison_multi(results_per_ds, output_dir)

def plot_1to1_comparison_multi(results_per_ds, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    species = ['NH4_N', 'NO2_N', 'NO3_N']
    species_titles = {'NH4_N': 'NH4-N', 'NO2_N': 'NO2-N', 'NO3_N': 'NO3-N'}

    zone_colors = {'unsaturated': '#2E7D32', 'saturated': '#1976D2'}
    zone_labels = {'unsaturated': 'USZ', 'saturated': 'SZ'}

    ds_labels_sorted = sorted(results_per_ds.keys(),
                               key=lambda k: results_per_ds[k].get('dry_duration', 0))
    ds_markers = {}
    marker_pool = ['o', 'D', '^', 'v', 'P']
    for i, ds_key in enumerate(ds_labels_sorted):
        ds_markers[ds_key] = marker_pool[i % len(marker_pool)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    csv_rows = []

    for col, sp in enumerate(species):
        ax = axes[col]
        all_vals = []

        for ds_key in ds_labels_sorted:
            ds = results_per_ds[ds_key]
            dry_hr = ds.get('dry_duration', 0)
            dry_label = f"{int(dry_hr)}hr" if dry_hr == int(dry_hr) else f"{dry_hr}hr"
            marker = ds_markers[ds_key]
            ds_exp = ds['exp_data']

            for zone in ['unsaturated', 'saturated']:
                color = zone_colors[zone]
                exp_mean = ds_exp['averages'][zone][sp]
                exp_std = ds_exp['std'][zone][sp]
                model_vals = ds['emc_samples'][zone][sp]

                if not model_vals:
                    continue

                model_mean = np.mean(model_vals)
                model_ci_low = np.percentile(model_vals, 2.5)
                model_ci_high = np.percentile(model_vals, 97.5)

                lbl = f"{zone_labels[zone]} {dry_label}"
                ax.errorbar(exp_mean, model_mean,
                           xerr=exp_std,
                           yerr=[[model_mean - model_ci_low],
                                 [model_ci_high - model_mean]],
                           fmt=marker, color=color, markersize=12, capsize=5,
                           linewidth=2, markeredgecolor='black',
                           markeredgewidth=0.5, label=lbl)
                all_vals.extend([exp_mean - exp_std, exp_mean + exp_std,
                                model_ci_low, model_ci_high])

                csv_rows.append({
                    'dataset': dry_label,
                    'zone': zone_labels[zone],
                    'species': species_titles[sp],
                    'exp_mean': f"{exp_mean:.4f}",
                    'exp_std': f"{exp_std:.4f}",
                    'model_mean': f"{model_mean:.4f}",
                    'model_ci_low': f"{model_ci_low:.4f}",
                    'model_ci_high': f"{model_ci_high:.4f}"
                })

        if all_vals:
            max_val = max(all_vals) * 1.3
            ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='1:1 line')
            ax.set_xlim(0, max_val)
            ax.set_ylim(0, max_val)

        ax.set_xlabel(f'Experimental {species_titles[sp]} (mg/L)')
        ax.set_ylabel(f'Model {species_titles[sp]} (mg/L)')
        ax.set_title(species_titles[sp])
        ax.legend(loc='upper left', fontsize=8)
        ax.set_aspect('equal', adjustable='box')

    plt.suptitle('HYBRID CALIBRATION: 1:1 Comparison (All Datasets)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'calibration_1to1.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: calibration_1to1.png")

    if csv_rows:
        csv_path = os.path.join(output_dir, 'calibration_1to1_data.csv')
        with open(csv_path, 'w') as f:
            header = 'dataset,zone,species,exp_mean,exp_std,model_mean,model_ci_low,model_ci_high'
            f.write(header + '\n')
            for row in csv_rows:
                f.write(','.join([row['dataset'], row['zone'], row['species'],
                                  row['exp_mean'], row['exp_std'], row['model_mean'],
                                  row['model_ci_low'], row['model_ci_high']]) + '\n')
        print(f"Saved: calibration_1to1_data.csv")

def plot_nh4_pathway_identifiability(model, output_dir):
    import scipy.stats as _stats
    from matplotlib.gridspec import GridSpec
    os.makedirs(output_dir, exist_ok=True)

    if model.stage1_result is None or model.stage2_result is None:
        print("Skipping identifiability plot — stages not complete.")
        return

    sz_chain  = model.stage1_result['chain_physical']    # (N, 5) — SZ kinetics
    usz_chain = model.stage2_result['chain_physical']    # (N, 5) — USZ kinetics
    idx_nit1, idx_amx = 0, 4

    priors = POSTERIOR_PARAM_BOUNDS
    zone_data = [
        ('USZ (Stage 2)', usz_chain, priors['k_nit1_uns'], priors['k_anammox_uns'],
         'k_nit1_uns', 'k_anammox_uns', '#2E7D32'),
        ('SZ (Stage 1)',  sz_chain,  priors['k_nit1_sat'], priors['k_anammox_sat'],
         'k_nit1_sat', 'k_anammox_sat', '#1976D2'),
    ]

    fig = plt.figure(figsize=(15, 7.5))
    gs = GridSpec(2, 5, figure=fig,
                  height_ratios=[1, 3.5],
                  width_ratios=[3.5, 1, 0.5, 3.5, 1],
                  hspace=0.04, wspace=0.04)

    def _panel_columns(zone_offset):
        col_scatter = 0 if zone_offset == 0 else 3
        col_right   = 1 if zone_offset == 0 else 4
        ax_s  = fig.add_subplot(gs[1, col_scatter])
        ax_mx = fig.add_subplot(gs[0, col_scatter], sharex=ax_s)
        ax_my = fig.add_subplot(gs[1, col_right],   sharey=ax_s)
        plt.setp(ax_mx.get_xticklabels(), visible=False)
        plt.setp(ax_my.get_yticklabels(), visible=False)
        return ax_s, ax_mx, ax_my

    def _verdict(abs_rho):
        if abs_rho >= 0.7:  return 'NON-IDENTIFIED',    '#C62828'
        if abs_rho >= 0.5:  return 'weakly identified', '#EF6C00'
        return 'well-identified', '#2E7D32'

    for zone_offset, (zone_label, chain, prior_x, prior_y, name_x, name_y, color) in enumerate(zone_data):
        ax_s, ax_mx, ax_my = _panel_columns(zone_offset)
        x = chain[:, idx_nit1]
        y = chain[:, idx_amx]

        try:
            pr = float(_stats.pearsonr(x, y)[0])
        except Exception:
            pr = float('nan')
        try:
            sr = float(_stats.spearmanr(x, y)[0])
        except Exception:
            sr = float('nan')
        rho_max = max(abs(pr) if np.isfinite(pr) else 0.0,
                      abs(sr) if np.isfinite(sr) else 0.0)
        verdict, verdict_color = _verdict(rho_max)

        hb = ax_s.hexbin(x, y, gridsize=40, cmap='Greens' if zone_offset == 0 else 'Blues',
                         mincnt=1, linewidths=0.0)
        ax_s.set_xlabel(f'{name_x}  (d$^{{-1}}$)', fontsize=11, fontweight='bold')
        ax_s.set_ylabel(f'{name_y}  (d$^{{-1}}$)', fontsize=11, fontweight='bold')

        ax_s.add_patch(plt.Rectangle((prior_x[0], prior_y[0]),
                                     prior_x[1] - prior_x[0],
                                     prior_y[1] - prior_y[0],
                                     fill=False, linestyle='--', linewidth=1.2,
                                     edgecolor='grey', label='Prior bounds'))

        med_x, med_y = float(np.median(x)), float(np.median(y))
        ax_s.plot(med_x, med_y, marker='x', markersize=14, markeredgewidth=3,
                  color='#C62828', zorder=5, label=f'Median ({med_x:.2f}, {med_y:.2f})')

        def _near_edge(val, bounds, tol=0.02):
            lo, hi = bounds
            span = hi - lo
            return (val - lo) < tol * span, (hi - val) < tol * span
        x_lo_pin, x_hi_pin = _near_edge(med_x, prior_x)
        y_lo_pin, y_hi_pin = _near_edge(med_y, prior_y)
        pin_msgs = []
        if x_lo_pin: pin_msgs.append(f'{name_x} pinned at LOWER prior ({prior_x[0]})')
        if x_hi_pin: pin_msgs.append(f'{name_x} pinned at UPPER prior ({prior_x[1]})')
        if y_lo_pin: pin_msgs.append(f'{name_y} pinned at LOWER prior ({prior_y[0]})')
        if y_hi_pin: pin_msgs.append(f'{name_y} pinned at UPPER prior ({prior_y[1]})')

        ax_s.legend(loc='upper right', fontsize=8, framealpha=0.92)
        ax_s.set_xlim(prior_x[0] - 0.05 * (prior_x[1] - prior_x[0]),
                      prior_x[1] + 0.05 * (prior_x[1] - prior_x[0]))
        ax_s.set_ylim(prior_y[0] - 0.05 * (prior_y[1] - prior_y[0]),
                      prior_y[1] + 0.05 * (prior_y[1] - prior_y[0]))

        ax_mx.hist(x, bins=40, color=color, alpha=0.75, edgecolor='black', linewidth=0.3)
        ax_mx.axvline(med_x, color='#C62828', linewidth=2)
        ax_mx.set_yticks([])
        ax_mx.set_title(
            f'{zone_label}  —  {verdict}\n'
            f'Pearson $\\rho$ = {pr:+.2f}    Spearman $\\rho$ = {sr:+.2f}',
            fontsize=11, fontweight='bold', color=verdict_color, pad=6)

        ax_my.hist(y, bins=40, orientation='horizontal',
                   color=color, alpha=0.75, edgecolor='black', linewidth=0.3)
        ax_my.axhline(med_y, color='#C62828', linewidth=2)
        ax_my.set_xticks([])

        if pin_msgs:
            ax_s.text(0.02, 0.02, 'PRIOR-EDGE PINNING:\n  ' + '\n  '.join(pin_msgs),
                      transform=ax_s.transAxes, fontsize=8.5, color='#C62828',
                      verticalalignment='bottom',
                      bbox=dict(facecolor='white', edgecolor='#C62828',
                                linewidth=1.0, alpha=0.92, boxstyle='round,pad=0.4'))

    fig.suptitle('NH$_4^+$ pathway identifiability — nitrification (k_nit1) vs anammox (k_anammox)\n'
                 'Strong negative correlation = the data cannot separate the two pathways',
                 fontsize=13, fontweight='bold', y=0.995)

    try:
        apply_bold_ticks(fig)
    except NameError:
        pass
    out_path = os.path.join(output_dir, 'nh4_pathway_identifiability.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: nh4_pathway_identifiability.png")

def plot_parameter_posteriors(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 5, figsize=(24, 8))

    usz_chain = model.stage2_result['chain_physical']
    for i, name in enumerate(model.STAGE2_KINETIC_NAMES):
        ax = axes[0, i]
        vals = usz_chain[:, i]
        ax.hist(vals, bins=50, density=True, color='#2E7D32', alpha=0.7,
                edgecolor='black', linewidth=0.3)
        ax.axvline(np.median(vals), color='red', linewidth=2, label=f'Median={np.median(vals):.3f}')
        ax.set_title(name, fontsize=10)
        ax.legend(fontsize=7)
        if i == 0:
            ax.set_ylabel('USZ Kinetics\n(Stage 2)', fontsize=11, fontweight='bold')

    sz_chain = model.stage1_result['chain_physical']
    for i, name in enumerate(model.STAGE1_PARAM_NAMES):
        ax = axes[1, i]
        vals = sz_chain[:, i]
        ax.hist(vals, bins=50, density=True, color='#1976D2', alpha=0.7,
                edgecolor='black', linewidth=0.3)
        ax.axvline(np.median(vals), color='red', linewidth=2, label=f'Median={np.median(vals):.3f}')
        ax.set_title(name, fontsize=10)
        ax.legend(fontsize=7)
        if i == 0:
            ax.set_ylabel('SZ Kinetics\n(Stage 1)', fontsize=11, fontweight='bold')

    plt.suptitle('SPIN-UP MODEL PARAMETER POSTERIORS\n'
                 '(Green=USZ kinetics, Blue=SZ kinetics — USZ ICs derived from spin-up)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'parameter_posteriors.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: parameter_posteriors.png")

def plot_stage1_batch_dynamics(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    sz_chain = model.stage1_result['chain_physical']
    n_samples = min(200, len(sz_chain))
    sample_idx = np.random.choice(len(sz_chain), n_samples, replace=False)

    sz_ic = model._sz_batch_ic.copy()

    all_results = []
    for idx in sample_idx:
        result = model.simulate_sz_batch(sz_chain[idx], sz_ic, model.dry_duration)
        if result:
            all_results.append(result)

    if not all_results:
        print("No valid results for Stage 1 batch plot")
        return

    species = ['NH4_N', 'NO2_N', 'NO3_N', 'O2', 'COD']
    species_titles = {'NH4_N': 'NH\u2084-N', 'NO2_N': 'NO\u2082-N', 'NO3_N': 'NO\u2083-N',
                      'O2': 'Dissolved O\u2082', 'COD': 'COD'}

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    for col, sp in enumerate(species):
        ax = axes[col]
        common_times = all_results[0]['time_hours']

        concs = np.array([np.interp(common_times, r['time_hours'], r['saturated'][sp])
                         for r in all_results])

        median = np.median(concs, axis=0)
        p05 = np.percentile(concs, 5, axis=0)
        p95 = np.percentile(concs, 95, axis=0)

        ax.fill_between(common_times, p05, p95, alpha=0.3, color='#1976D2', label='90% CI')
        ax.plot(common_times, median, color='#1976D2', linewidth=2, label='Median')

        if sp in model.exp_data['averages']['saturated']:
            exp_val = model.exp_data['averages']['saturated'][sp]
            exp_std = model.exp_data['std']['saturated'].get(sp, 0)
            ax.axhline(exp_val, color='red', linestyle='--', linewidth=1.5, label=f'SZ EMC={exp_val:.2f}')
            ax.axhspan(exp_val - exp_std, exp_val + exp_std, alpha=0.1, color='red')

        if sp in sz_ic:
            ax.axhline(sz_ic[sp], color='green', linestyle=':', linewidth=1.5, label=f'IC={sz_ic[sp]:.2f}')

        ax.set_xlabel('Time (hours)')
        ax.set_ylabel('Concentration (mg/L)')
        ax.set_title(f'SZ Batch: {species_titles[sp]}')
        ax.legend(fontsize=7)
        ax.set_ylim(bottom=0)
        if sp == 'NH4_N':
            ax.set_ylim(0, NH4_YLIM_SZ)

    plt.suptitle(f'STAGE 1: SZ BATCH REACTOR DYNAMICS ({model.dry_duration:.0f}h)\n'
                 'Green dashed=Initial (USZ EMC), Red dashed=Target (SZ EMC)',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'stage1_batch_dynamics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: stage1_batch_dynamics.png")

def plot_full_cycle_dynamics(ensemble_result, exp_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    wet1_results = ensemble_result.get('wet1_results', [])
    dry_results = ensemble_result.get('dry_results', [])
    wet2_results = ensemble_result.get('wet2_results', [])

    if not dry_results:
        print("No dry results for full cycle plot")
        return

    dry_duration = dry_results[0]['time_hours'][-1]

    wet1_duration = 0
    if wet1_results:
        wet1_duration = wet1_results[0]['local_time_s'].values[-1] / 3600.0

    wet2_duration = 0
    if wet2_results:
        wet2_duration = wet2_results[0]['local_time_s'].values[-1] / 3600.0

    print(f"Wet1 phase duration: {wet1_duration:.2f} hours")
    print(f"Dry phase duration: {dry_duration:.1f} hours")
    print(f"Wet2 phase duration: {wet2_duration:.2f} hours")

    species_list = ['NH4_N', 'NO2_N', 'NO3_N', 'O2', 'COD']
    species_titles = {
        'NH4_N': 'NH4-N', 'NO2_N': 'NO2-N', 'NO3_N': 'NO3-N',
        'O2': 'Dissolved Oxygen', 'COD': 'COD'
    }
    zones = ['unsaturated', 'saturated']
    zone_titles = {'unsaturated': 'UNSATURATED ZONE', 'saturated': 'SATURATED ZONE'}
    zone_colors = {'unsaturated': '#2E7D32', 'saturated': '#1976D2'}

    wet_scale = dry_duration * 0.15 / max(wet1_duration, 0.01)

    wet1_start = 0
    wet1_end = wet1_duration * wet_scale
    dry_start = wet1_end
    dry_end = dry_start + dry_duration
    wet2_start = dry_end
    wet2_end = wet2_start + wet2_duration * wet_scale

    fig_combined, axes_combined = plt.subplots(2, 5, figsize=(26, 10))

    for row, zone in enumerate(zones):
        for col, sp in enumerate(species_list):
            ax = axes_combined[row, col]

            col_prefix = 'USZ_' if zone == 'unsaturated' else 'SZ_'
            col_name = f'{col_prefix}{sp}'

            all_vals = []

            wet1_median = wet1_p05 = wet1_p95 = None
            common_wet1_times = None

            if wet1_results:
                wet1_times_list, wet1_concs_list = [], []
                for wr in wet1_results:
                    if col_name in wr.columns:
                        wet1_times_list.append(wr['local_time_s'].values / 3600.0)
                        wet1_concs_list.append(wr[col_name].values)
                if wet1_concs_list:
                    min_len = min(len(t) for t in wet1_times_list)
                    common_wet1_times = wet1_times_list[0][:min_len]
                    interp_wet1 = np.array([np.interp(common_wet1_times, t, c)
                                            for t, c in zip(wet1_times_list, wet1_concs_list)])
                    wet1_median = np.median(interp_wet1, axis=0)
                    wet1_p05 = np.percentile(interp_wet1, 5, axis=0)
                    wet1_p95 = np.percentile(interp_wet1, 95, axis=0)
                    all_vals.extend(wet1_p95)

            dry_median = dry_p05 = dry_p95 = None
            common_dry_times = None

            if dry_results:
                dry_times_list, dry_concs_list = [], []
                for dr in dry_results:
                    if zone in dr and sp in dr[zone]:
                        dry_times_list.append(dr['time_hours'])
                        dry_concs_list.append(dr[zone][sp])
                if dry_concs_list:
                    common_dry_times = dry_times_list[0]
                    interp_dry = np.array([np.interp(common_dry_times, t, c)
                                           for t, c in zip(dry_times_list, dry_concs_list)])
                    dry_median = np.median(interp_dry, axis=0)
                    dry_p05 = np.percentile(interp_dry, 5, axis=0)
                    dry_p95 = np.percentile(interp_dry, 95, axis=0)
                    all_vals.extend(dry_p95)

            wet2_median = wet2_p05 = wet2_p95 = None
            common_wet2_times = None

            if wet2_results:
                wet2_times_list, wet2_concs_list = [], []
                for wr in wet2_results:
                    if col_name in wr.columns:
                        wet2_times_list.append(wr['local_time_s'].values / 3600.0)
                        wet2_concs_list.append(wr[col_name].values)
                if wet2_concs_list:
                    min_len = min(len(t) for t in wet2_times_list)
                    common_wet2_times = wet2_times_list[0][:min_len]
                    interp_wet2 = np.array([np.interp(common_wet2_times, t, c)
                                            for t, c in zip(wet2_times_list, wet2_concs_list)])
                    wet2_median = np.median(interp_wet2, axis=0)
                    wet2_p05 = np.percentile(interp_wet2, 5, axis=0)
                    wet2_p95 = np.percentile(interp_wet2, 95, axis=0)
                    all_vals.extend(wet2_p95)

            if dry_median is not None and wet2_median is not None:
                wet2_median[0] = dry_median[-1]
                wet2_p05[0] = dry_p05[-1]
                wet2_p95[0] = dry_p95[-1]

            if wet1_median is not None and dry_median is not None:
                dry_median[0] = wet1_median[-1]
                dry_p05[0] = wet1_p05[-1]
                dry_p95[0] = wet1_p95[-1]

            y_max = max(all_vals) * 1.1 if all_vals else 10

            ax.axvspan(wet1_start, wet1_end, alpha=0.15, color='#FFCDD2')
            ax.axvspan(dry_start, dry_end, alpha=0.15, color='#FFF9C4')
            ax.axvspan(wet2_start, wet2_end, alpha=0.15, color='#FFCDD2')

            if common_wet1_times is not None and wet1_median is not None:
                scaled_wet1_times = wet1_start + common_wet1_times * wet_scale
                ax.fill_between(scaled_wet1_times, wet1_p05, wet1_p95,
                               alpha=0.3, color=zone_colors[zone])
                ax.plot(scaled_wet1_times, wet1_median,
                       color=zone_colors[zone], linewidth=2)

            if common_dry_times is not None and dry_median is not None:
                scaled_dry_times = dry_start + common_dry_times
                ax.fill_between(scaled_dry_times, dry_p05, dry_p95,
                               alpha=0.3, color=zone_colors[zone])
                ax.plot(scaled_dry_times, dry_median,
                       color=zone_colors[zone], linewidth=2)

            if common_wet2_times is not None and wet2_median is not None:
                scaled_wet2_times = wet2_start + common_wet2_times * wet_scale
                ax.fill_between(scaled_wet2_times, wet2_p05, wet2_p95,
                               alpha=0.3, color=zone_colors[zone])
                ax.plot(scaled_wet2_times, wet2_median,
                       color=zone_colors[zone], linewidth=2)

            ax.axvline(x=wet1_end, color='black', linestyle='-', linewidth=1.5, alpha=0.7)
            ax.axvline(x=dry_end, color='black', linestyle='-', linewidth=1.5, alpha=0.7)

            ax.text(wet1_start + (wet1_end - wet1_start)/2, y_max * 0.97, 'WET',
                   ha='center', va='top', fontsize=8, fontweight='bold', color='#C62828')
            ax.text(dry_start + (dry_end - dry_start)/2, y_max * 0.97, 'DRY',
                   ha='center', va='top', fontsize=8, fontweight='bold', color='#666666')
            ax.text(wet2_start + (wet2_end - wet2_start)/2, y_max * 0.97, 'WET',
                   ha='center', va='top', fontsize=8, fontweight='bold', color='#C62828')

            gap = (wet2_end - wet1_start) * 0.015

            wet1_end_min = wet1_duration * 60
            wet1_ticks_scaled = [wet1_start]
            wet1_labels = [f'{0:.0f}m']

            trans1_tick = [wet1_end + gap * 0.5]
            trans1_label = [f'{wet1_end_min:.0f}m|0h']

            dry_ticks_actual = [dry_duration/2]
            dry_ticks_scaled = [dry_start + t for t in dry_ticks_actual]
            dry_labels = [f'{t:.0f}h' for t in dry_ticks_actual]

            wet2_end_min = wet2_duration * 60
            trans2_tick = [dry_end + gap * 0.5]
            trans2_label = [f'{dry_duration:.0f}h|0m']

            wet2_ticks_scaled = [wet2_start + wet2_end_min/60 * wet_scale]
            wet2_labels = [f'{wet2_end_min:.0f}m']

            all_ticks = wet1_ticks_scaled + trans1_tick + dry_ticks_scaled + trans2_tick + wet2_ticks_scaled
            all_labels_list = wet1_labels + trans1_label + dry_labels + trans2_label + wet2_labels

            ax.set_xticks(all_ticks)
            ax.set_xticklabels(all_labels_list, fontsize=6)

            minor_ticks = []
            for t in range(0, int(wet1_end_min) + 1, 5):
                st = wet1_start + t/60 * wet_scale
                if st not in all_ticks:
                    minor_ticks.append(st)
            dry_minor_interval = 12 if dry_duration > 48 else 6
            for t in range(0, int(dry_duration) + 1, dry_minor_interval):
                st = dry_start + t
                if st not in all_ticks:
                    minor_ticks.append(st)
            for t in range(0, int(wet2_end_min) + 1, 5):
                st = wet2_start + t/60 * wet_scale
                if st not in all_ticks:
                    minor_ticks.append(st)

            ax.set_xticks(minor_ticks, minor=True)
            ax.tick_params(axis='x', which='minor', length=3, width=0.8)
            ax.tick_params(axis='x', which='major', length=6, width=1.2)

            n_yticks = 5
            y_tick_interval = y_max / (n_yticks - 1) if n_yticks > 1 else y_max
            if y_max > 10:
                y_tick_interval = np.ceil(y_tick_interval / 5) * 5
            elif y_max > 1:
                y_tick_interval = np.ceil(y_tick_interval)
            else:
                y_tick_interval = np.ceil(y_tick_interval * 10) / 10

            if y_tick_interval > 0:
                y_major_ticks = np.arange(0, y_max + y_tick_interval/2, y_tick_interval)
                y_major_ticks = y_major_ticks[y_major_ticks <= y_max * 1.05]
                ax.set_yticks(y_major_ticks)

                y_minor_interval = y_tick_interval / 5
                y_minor_ticks = np.arange(0, y_max + y_minor_interval/2, y_minor_interval)
                y_minor_ticks = [t for t in y_minor_ticks if t not in y_major_ticks and t <= y_max * 1.05]
                ax.set_yticks(y_minor_ticks, minor=True)
                ax.tick_params(axis='y', which='minor', length=3, width=0.8)
                ax.tick_params(axis='y', which='major', length=6, width=1.2)

            ax.set_xlim(wet1_start, wet2_end)
            if sp == 'NH4_N' and zone in NH4_YLIM:
                y_max = min(y_max, NH4_YLIM[zone])
            ax.set_ylim(0, y_max)
            ax.set_xlabel('Time (Wet: minutes, Dry: hours)', fontsize=9)
            ax.set_ylabel('Concentration (mg/L)', fontsize=9)
            ax.set_title(f'{zone_titles[zone]}: {species_titles[sp]}', fontsize=10)

    plt.suptitle(f'MATURE CYCLE: Wet ({wet1_duration*60:.0f}min) -> Dry ({dry_duration:.0f}h) -> Wet ({wet2_duration*60:.0f}min)\n'
                 f'(Wet phases scaled for visibility)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'wet_dry_wet_cycle_dynamics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: wet_dry_wet_cycle_dynamics.png")

def plot_literature_comparison(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    combined_chain = model.get_combined_chain()
    if combined_chain is None:
        return

    rate_mapping = [
        ('k_nit1_uns', 'k_nit1', 0), ('k_nit1_sat', 'k_nit1', 1),
        ('k_nit2_uns', 'k_nit2', 2), ('k_nit2_sat', 'k_nit2', 3),
        ('k_den1_uns', 'k_den1', 4), ('k_den1_sat', 'k_den1', 5),
        ('k_den2_uns', 'k_den2', 6), ('k_den2_sat', 'k_den2', 7),
        ('k_anammox_uns', 'k_anammox', 8), ('k_anammox_sat', 'k_anammox', 9)
    ]

    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    names = []
    medians = []
    ci_lows = []
    ci_highs = []
    lit_lows = []
    lit_highs = []
    colors = []

    for param_name, lit_key, idx in rate_mapping:
        vals = combined_chain[:, idx]
        names.append(param_name)
        medians.append(np.median(vals))
        ci_lows.append(np.percentile(vals, 2.5))
        ci_highs.append(np.percentile(vals, 97.5))
        lit_lows.append(LITERATURE_RATES[lit_key]['range'][0])
        lit_highs.append(LITERATURE_RATES[lit_key]['range'][1])
        colors.append('#2E7D32' if 'uns' in param_name else '#1976D2')

    y_pos = np.arange(len(names))

    for i in range(len(names)):
        ax.barh(y_pos[i], lit_highs[i] - lit_lows[i], left=lit_lows[i],
               height=0.4, color='lightgray', alpha=0.5, edgecolor='gray')

    for i in range(len(names)):
        ax.errorbar(medians[i], y_pos[i],
                    xerr=[[medians[i] - ci_lows[i]], [ci_highs[i] - medians[i]]],
                    fmt='o', color=colors[i], markersize=8, capsize=5, linewidth=2)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel('Kinetic parameter value (d$^{-1}$ for nitrification/denitrification; apparent mg-N L$^{-1}$ d$^{-1}$ equivalent for anammox)')
    ax.set_title('Calibrated Parameters vs Defensible Literature / Calibration Ranges\n(Gray=range, Colored=Calibrated 95% CI; anammox is apparent volumetric capacity)')

    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'literature_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: literature_comparison.png")

def plot_zone_rate_comparison_boxplot(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    combined_chain = model.get_combined_chain()
    if combined_chain is None or len(combined_chain) < 20:
        print("WARNING: Insufficient chain data for zone comparison box plot")
        return

    process_groups = [
        {'name': 'Nit. Step 1\n(NH₄→NO₂)',  'usz_idx': 0, 'sz_idx': 1, 'short': 'k_nit1'},
        {'name': 'Nit. Step 2\n(NO₂→NO₃)',  'usz_idx': 2, 'sz_idx': 3, 'short': 'k_nit2'},
        {'name': 'Den. Step 1\n(NO₃→NO₂)',  'usz_idx': 4, 'sz_idx': 5, 'short': 'k_den1'},
        {'name': 'Den. Step 2\n(NO₂→N₂)',   'usz_idx': 6, 'sz_idx': 7, 'short': 'k_den2'},
        {'name': 'Anammox\n(NH₄+NO₂→N₂)',   'usz_idx': 8, 'sz_idx': 9, 'short': 'k_anx'},
    ]

    fig, axes = plt.subplots(1, 5, figsize=(20, 6), sharey=False)
    fig.suptitle('Zone-Specific Rate Constant Comparison: USZ vs SZ\n'
                 '(MCMC Posterior Distributions)',
                 fontsize=14, fontweight='bold')

    for g_idx, grp in enumerate(process_groups):
        ax = axes[g_idx]

        usz_data = combined_chain[:, grp['usz_idx']]
        sz_data = combined_chain[:, grp['sz_idx']]

        bp = ax.boxplot([usz_data, sz_data],
                        labels=['', ''],
                        patch_artist=True, widths=0.5,
                        medianprops={'color': 'black', 'linewidth': 2.5},
                        whiskerprops={'linewidth': 1.5},
                        capprops={'linewidth': 1.5},
                        flierprops={'markersize': 3, 'alpha': 0.4})

        bp['boxes'][0].set_facecolor('#2E7D32')
        bp['boxes'][0].set_alpha(0.6)
        bp['boxes'][0].set_edgecolor('#1B5E20')
        bp['boxes'][1].set_facecolor('#1565C0')
        bp['boxes'][1].set_alpha(0.6)
        bp['boxes'][1].set_edgecolor('#0D47A1')

        ax.set_title(grp['name'], fontsize=11, fontweight='bold')
        ax.set_ylabel('Rate (d⁻¹)', fontsize=10)

    plt.tight_layout()
    filepath = os.path.join(output_dir, 'zone_rate_comparison_boxplot.png')
    apply_bold_ticks(plt.gcf())
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: zone_rate_comparison_boxplot.png")

def plot_zone_rate_summary(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    combined_chain = model.get_combined_chain()
    if combined_chain is None or len(combined_chain) < 20:
        print("WARNING: Insufficient chain data for zone rate summary")
        return

    process_info = [
        {'label': 'Nitrification\nStep 1', 'usz_idx': 0, 'sz_idx': 1},
        {'label': 'Nitrification\nStep 2', 'usz_idx': 2, 'sz_idx': 3},
        {'label': 'Denitrification\nStep 1', 'usz_idx': 4, 'sz_idx': 5},
        {'label': 'Denitrification\nStep 2', 'usz_idx': 6, 'sz_idx': 7},
        {'label': 'Anammox',    'usz_idx': 8, 'sz_idx': 9},
    ]

    x = np.arange(len(process_info))
    bar_width = 0.35

    usz_medians = []
    usz_q25 = []
    usz_q75 = []
    sz_medians = []
    sz_q25 = []
    sz_q75 = []

    for p in process_info:
        usz_vals = combined_chain[:, p['usz_idx']]
        sz_vals = combined_chain[:, p['sz_idx']]
        usz_medians.append(np.median(usz_vals))
        usz_q25.append(np.percentile(usz_vals, 25))
        usz_q75.append(np.percentile(usz_vals, 75))
        sz_medians.append(np.median(sz_vals))
        sz_q25.append(np.percentile(sz_vals, 25))
        sz_q75.append(np.percentile(sz_vals, 75))

    usz_med = np.array(usz_medians)
    sz_med = np.array(sz_medians)
    usz_err_lo = usz_med - np.array(usz_q25)
    usz_err_hi = np.array(usz_q75) - usz_med
    sz_err_lo = sz_med - np.array(sz_q25)
    sz_err_hi = np.array(sz_q75) - sz_med

    fig, ax = plt.subplots(figsize=(14, 7))

    bars_usz = ax.bar(x - bar_width / 2, usz_med, bar_width,
                       yerr=[usz_err_lo, usz_err_hi],
                       label='USZ (Unsaturated)', color='#2E7D32', alpha=0.7,
                       edgecolor='#1B5E20', linewidth=1.2, capsize=5)

    bars_sz = ax.bar(x + bar_width / 2, sz_med, bar_width,
                      yerr=[sz_err_lo, sz_err_hi],
                      label='SZ (Saturated)', color='#1565C0', alpha=0.7,
                      edgecolor='#0D47A1', linewidth=1.2, capsize=5)

    ax.set_xticks(x)
    ax.set_xticklabels([p['label'] for p in process_info], fontsize=11)
    ax.set_ylabel('Rate Constant (d⁻¹)', fontsize=12, fontweight='bold')
    ax.set_title('Zone-Specific SNAD Rate Constants\n'
                 '(Median ± IQR from MCMC Posterior)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='upper left', framealpha=0.9)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    filepath = os.path.join(output_dir, 'zone_rate_summary_bar.png')
    apply_bold_ticks(plt.gcf())
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: zone_rate_summary_bar.png")

def save_calibration_report(model, ensemble_result, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, 'calibration_report.txt')
    exp_data = model.exp_data

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("ANAMMOX BIORETENTION MODEL - HYBRID TWO-STAGE CALIBRATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("APPROACH:\n")
        f.write("  Stage 1: SZ kinetics via batch reactor (5 params)\n")
        f.write("  Stage 2: USZ kinetics via spin-up to cyclic steady state (5 params)\n")
        f.write("  USZ ICs DERIVED from spin-up (not calibrated)\n")
        f.write("  SZ ICs DERIVED from Stage 1 (not calibrated)\n")
        f.write(f"  Total calibrated parameters: 10\n\n")

        f.write("-" * 80 + "\n")
        f.write("STAGE 1: SATURATED ZONE KINETICS (SZ batch reactor)\n")
        f.write("-" * 80 + "\n")
        f.write(f"Acceptance rate: {model.stage1_result['acceptance_rate']:.3f}\n")
        f.write(f"MCMC samples: {len(model.stage1_result['chain_physical'])}\n\n")

        sz_chain = model.stage1_result['chain_physical']
        for i, name in enumerate(model.STAGE1_PARAM_NAMES):
            vals = sz_chain[:, i]
            f.write(f"  {name:<16} Median={np.median(vals):.4f}  "
                   f"95%CI=[{np.percentile(vals, 2.5):.4f}, {np.percentile(vals, 97.5):.4f}]\n")

        f.write(f"\nSZ end-of-dry state (DERIVED, used as SZ ICs in Stage 2):\n")
        if model._sz_end_of_dry:
            for key, val in model._sz_end_of_dry.items():
                f.write(f"  {key} = {val:.3f} mg/L\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("STAGE 2: USZ KINETICS (spin-up derived USZ ICs)\n")
        f.write("-" * 80 + "\n")
        f.write(f"Acceptance rate: {model.stage2_result['acceptance_rate']:.3f}\n")
        f.write(f"MCMC samples: {len(model.stage2_result['chain_physical'])}\n\n")

        usz_chain = model.stage2_result['chain_physical']
        for i, name in enumerate(model.STAGE2_PARAM_NAMES):
            vals = usz_chain[:, i]
            f.write(f"  {name:<16} Median={np.median(vals):.4f}  "
                   f"95%CI=[{np.percentile(vals, 2.5):.4f}, {np.percentile(vals, 97.5):.4f}]\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("CALIBRATION FIT QUALITY\n")
        f.write("-" * 80 + "\n")

        total_error = []
        for zone in ['unsaturated', 'saturated']:
            f.write(f"\n{zone.upper()} ZONE:\n")
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                exp_val = exp_data['averages'][zone][sp]
                model_vals = ensemble_result['emc_samples'][zone][sp]
                if model_vals:
                    model_mean = np.mean(model_vals)
                    model_ci_low = np.percentile(model_vals, 2.5)
                    model_ci_high = np.percentile(model_vals, 97.5)
                    error = 100 * abs(model_mean - exp_val) / max(exp_val, 0.001)
                    total_error.append(error)
                    f.write(f"  {sp}: Exp={exp_val:.3f}, Model={model_mean:.3f} "
                           f"[{model_ci_low:.3f}, {model_ci_high:.3f}], Error={error:.1f}%\n")

        if total_error:
            f.write(f"\nOverall mean error: {np.mean(total_error):.1f}%\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("LITERATURE COMPARISON\n")
        f.write("-" * 80 + "\n")

        combined = model.get_combined_params()
        if combined is not None:
            rate_mapping = [
                ('k_nit1_uns', 'k_nit1', 0), ('k_nit1_sat', 'k_nit1', 1),
                ('k_nit2_uns', 'k_nit2', 2), ('k_nit2_sat', 'k_nit2', 3),
                ('k_den1_uns', 'k_den1', 4), ('k_den1_sat', 'k_den1', 5),
                ('k_den2_uns', 'k_den2', 6), ('k_den2_sat', 'k_den2', 7),
                ('k_anammox_uns', 'k_anammox', 8), ('k_anammox_sat', 'k_anammox', 9)
            ]
            for param_name, lit_key, idx in rate_mapping:
                cal_val = combined[idx]
                lit_range = LITERATURE_RATES[lit_key]['range']
                in_range = "YES" if lit_range[0] <= cal_val <= lit_range[1] else "NO"
                lit_unit = LITERATURE_RATES[lit_key].get('unit', '')
                lit_notes = LITERATURE_RATES[lit_key].get('notes', '')
                f.write(f"  {param_name}: {cal_val:.4f} (Range: {lit_range[0]}-{lit_range[1]} {lit_unit}) "
                       f"In range: {in_range}")
                if lit_notes:
                    f.write(f" | Note: {lit_notes}")
                f.write("\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 80 + "\n")

    print("Saved: calibration_report.txt")

    combined_chain = model.get_combined_chain()
    if combined_chain is not None:
        summary_data = []
        for i, name in enumerate(model.ALL_PARAM_NAMES):
            vals = combined_chain[:, i]
            summary_data.append({
                'Parameter': name,
                'Median': np.median(vals),
                'Mean': np.mean(vals),
                'Std': np.std(vals),
                'CI_2.5%': np.percentile(vals, 2.5),
                'CI_97.5%': np.percentile(vals, 97.5)
            })
        pd.DataFrame(summary_data).to_csv(os.path.join(output_dir, 'parameter_summary.csv'), index=False)
        print("Saved: parameter_summary.csv")

def _compute_exp_data_from_subset(data_points):
    avg = {'saturated': {}, 'unsaturated': {}}
    std = {'saturated': {}, 'unsaturated': {}}

    for zone in ['saturated', 'unsaturated']:
        for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
            vals = [dp[zone][sp] for dp in data_points]
            avg[zone][sp] = float(np.mean(vals))
            std[zone][sp] = float(max(np.std(vals, ddof=1) if len(vals) > 1 else 0.01, 0.01))

    return {
        'averages': avg,
        'std': std,
        'raw_data': data_points
    }

def _stratified_split(data_points, cal_fraction=0.70, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    n = len(data_points)
    if n < 5:
        idx = rng.permutation(n)
        n_cal = max(2, int(n * cal_fraction))
        return [data_points[i] for i in idx[:n_cal]], [data_points[i] for i in idx[n_cal:]]

    nh4_vals = np.array([dp['unsaturated']['NH4_N'] for dp in data_points])
    tertile_edges = np.percentile(nh4_vals, [33.3, 66.7])

    strata = [[], [], []]
    for i, v in enumerate(nh4_vals):
        if v <= tertile_edges[0]:
            strata[0].append(i)
        elif v <= tertile_edges[1]:
            strata[1].append(i)
        else:
            strata[2].append(i)

    cal_idx = []
    val_idx = []

    for stratum in strata:
        if len(stratum) == 0:
            continue
        perm = rng.permutation(stratum)
        n_cal = max(1, int(len(stratum) * cal_fraction))
        cal_idx.extend(perm[:n_cal].tolist())
        val_idx.extend(perm[n_cal:].tolist())

    if len(val_idx) == 0:
        val_idx.append(cal_idx.pop())

    cal_points = [data_points[i] for i in cal_idx]
    val_points = [data_points[i] for i in val_idx]

    return cal_points, val_points

def _resample_with_replacement(data_points, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    n = len(data_points)
    drawn_idx = rng.choice(n, size=n, replace=True)

    cal_points = [data_points[i] for i in drawn_idx]

    oob_idx = sorted(set(range(n)) - set(drawn_idx))
    val_points = [data_points[i] for i in oob_idx]

    if len(val_points) == 0:
        val_points.append(cal_points.pop())

    return cal_points, val_points

def _compute_validation_metrics(ensemble_emc, val_points):
    metrics = {}

    for zone in ['unsaturated', 'saturated']:
        metrics[zone] = {}
        for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
            model_vals = ensemble_emc[zone].get(sp, [])
            if not model_vals or len(model_vals) == 0:
                continue

            model_mean = np.mean(model_vals)
            model_ci_low = np.percentile(model_vals, 2.5)
            model_ci_high = np.percentile(model_vals, 97.5)

            obs_vals = [dp[zone][sp] for dp in val_points]
            n_obs = len(obs_vals)

            if n_obs == 0:
                continue

            sq_errors = [(model_mean - obs) ** 2 for obs in obs_vals]
            rmse = np.sqrt(np.mean(sq_errors))

            sum_obs = sum(obs_vals)
            if abs(sum_obs) > 1e-10:
                pbias = 100.0 * sum(obs - model_mean for obs in obs_vals) / sum_obs
            else:
                pbias = 0.0

            re_vals = []
            for obs in obs_vals:
                if abs(obs) > 1e-6:
                    re_vals.append(100.0 * abs(model_mean - obs) / obs)
                else:
                    re_vals.append(100.0 * abs(model_mean - obs) / 0.001)
            mean_re = np.mean(re_vals) if re_vals else 0.0

            n_covered = sum(1 for obs in obs_vals
                           if model_ci_low <= obs <= model_ci_high)
            coverage = n_covered / n_obs if n_obs > 0 else 0.0

            metrics[zone][sp] = {
                'RMSE': rmse,
                'PBIAS': pbias,
                'RE_mean': mean_re,
                'coverage_95': coverage,
                'model_mean': model_mean,
                'model_ci_low': model_ci_low,
                'model_ci_high': model_ci_high,
                'n_obs': n_obs,
                'obs_mean': np.mean(obs_vals)
            }

    return metrics

def run_bootstrap_validation(exp_data, config, flow_data,
                             n_bootstrap=100, cal_fraction=0.70,
                             n_iter_s1=5000, burnin_s1=1000,
                             n_iter_s2=5000, burnin_s2=1000,
                             n_ensemble=100, output_dir=None,
                             resample_method='replacement',
                             n_posterior_samples_to_save=50,
                             additional_datasets=None):
    raw_data = exp_data['raw_data']
    n_total = len(raw_data)

    if n_total < 5:
        print(f"ERROR: Bootstrap validation requires at least 5 data points (have {n_total})")
        return None

    print(f"\n{'='*80}")
    print(f"BOOTSTRAP VALIDATION ({'Resample with Replacement' if resample_method == 'replacement' else '70/30 Stratified Split'})")
    print(f"{'='*80}")
    print(f"Total data points (primary): {n_total}")
    if resample_method == 'replacement':
        print(f"Method: Draw N from N with replacement, out-of-bag = validation (~37%)")
    else:
        print(f"Calibration/Validation split: {cal_fraction*100:.0f}/{(1-cal_fraction)*100:.0f}%")

    add_ds_list = additional_datasets if additional_datasets else []
    if add_ds_list:
        print(f"Additional datasets: {len(add_ds_list)}")
        for add_exp, add_cfg in add_ds_list:
            n_add = len(add_exp.get('raw_data', []))
            print(f"  {add_cfg.get('name', '?')} — {n_add} data points (dry={add_cfg['dry_duration']}h)")

    print(f"Bootstrap iterations: {n_bootstrap}")
    print(f"MCMC per iteration: Stage1={n_iter_s1} (burnin={burnin_s1}), "
          f"Stage2={n_iter_s2} (burnin={burnin_s2})")
    print(f"Ensemble samples per iteration: {n_ensemble}")
    print(f"Posterior samples saved per iteration: {n_posterior_samples_to_save}")
    print(f"{'='*80}\n")

    rng = np.random.default_rng(seed=42)

    all_metrics = []
    all_acceptance_rates = {'stage1': [], 'stage2': []}
    all_pred_vs_obs = {'calibration': [], 'validation': []}
    all_calibrated_params = {'stage1': [], 'stage2': [], 'combined_10': []}
    all_posterior_samples = {'stage1': [], 'stage2': []}
    n_successful = 0
    n_failed = 0

    for b in range(n_bootstrap):
        print(f"\n{'─'*60}")
        print(f"BOOTSTRAP ITERATION {b+1}/{n_bootstrap}")
        print(f"{'─'*60}")

        np.random.seed(42 + b)

        if resample_method == 'replacement':
            cal_points, val_points = _resample_with_replacement(raw_data, rng)
        else:
            cal_points, val_points = _stratified_split(raw_data, cal_fraction, rng)
        print(f"  Primary: {len(cal_points)} cal, {len(val_points)} val (OOB)")

        add_cal_datasets = []
        add_val_datasets = []
        for add_exp, add_cfg in add_ds_list:
            add_raw = add_exp.get('raw_data', [])
            if len(add_raw) >= 3:
                if resample_method == 'replacement':
                    a_cal, a_val = _resample_with_replacement(add_raw, rng)
                else:
                    a_cal, a_val = _stratified_split(add_raw, cal_fraction, rng)
                a_cal_exp = _compute_exp_data_from_subset(a_cal)
                add_cal_datasets.append((a_cal_exp, add_cfg))
                add_val_datasets.append(a_val)
                print(f"  {add_cfg.get('name', '?')}: {len(a_cal)} cal, {len(a_val)} val")
            else:
                add_cal_datasets.append((add_exp, add_cfg))
                add_val_datasets.append([])

        cal_exp_data = _compute_exp_data_from_subset(cal_points)
        print(f"  Cal USZ EMC: NH4={cal_exp_data['averages']['unsaturated']['NH4_N']:.2f}, "
              f"NO2={cal_exp_data['averages']['unsaturated']['NO2_N']:.3f}, "
              f"NO3={cal_exp_data['averages']['unsaturated']['NO3_N']:.2f}")
        print(f"  Cal SZ  EMC: NH4={cal_exp_data['averages']['saturated']['NH4_N']:.2f}, "
              f"NO2={cal_exp_data['averages']['saturated']['NO2_N']:.3f}, "
              f"NO3={cal_exp_data['averages']['saturated']['NO3_N']:.2f}")

        try:
            model_b = HybridAnammoxModel(cal_exp_data, config,
                                         additional_datasets=add_cal_datasets if add_cal_datasets else None)
            wet_phases = model_b.setup_calibration(flow_data, config['inflow'], N_tanks=3)

            if not wet_phases:
                print(f"  WARNING: No wet phases detected — skipping iteration {b+1}")
                n_failed += 1
                continue

            stage1_result = model_b.run_stage1_mcmc(
                n_iterations=n_iter_s1, burnin=burnin_s1
            )
            if stage1_result is None:
                print(f"  WARNING: Stage 1 failed — skipping iteration {b+1}")
                n_failed += 1
                continue

            stage2_result = model_b.run_stage2_mcmc(
                n_iterations=n_iter_s2, burnin=burnin_s2
            )
            if stage2_result is None:
                print(f"  WARNING: Stage 2 failed — skipping iteration {b+1}")
                n_failed += 1
                continue

            all_acceptance_rates['stage1'].append(stage1_result['acceptance_rate'])
            all_acceptance_rates['stage2'].append(stage2_result['acceptance_rate'])

            sz_chain_full = model_b.stage1_result['chain_physical']
            usz_chain_full = model_b.stage2_result['chain_physical']
            n_avail = min(len(sz_chain_full), len(usz_chain_full))
            n_save = min(n_posterior_samples_to_save, n_avail)
            if n_save > 0:
                save_idx = rng.choice(n_avail, n_save, replace=False)
                all_posterior_samples['stage1'].append(sz_chain_full[save_idx].copy())
                all_posterior_samples['stage2'].append(usz_chain_full[save_idx].copy())

        except Exception as e:
            print(f"  WARNING: MCMC failed with error: {e} — skipping iteration {b+1}")
            n_failed += 1
            continue

        try:
            results_per_ds = model_b.run_ensemble_predictions_per_dataset(n_samples=n_ensemble)
            if results_per_ds is None or all(
                    r['n_successful'] == 0 for r in results_per_ds.values()):
                print(f"  WARNING: Ensemble failed — skipping iteration {b+1}")
                n_failed += 1
                continue
        except Exception as e:
            print(f"  WARNING: Ensemble failed with error: {e} — skipping iteration {b+1}")
            n_failed += 1
            continue

        ds_point_map = {}
        primary_label = f"{int(config['dry_duration'])}hr"
        ds_point_map[primary_label] = (cal_points, val_points)
        for i, (add_exp, add_cfg) in enumerate(add_ds_list):
            add_label = f"{int(add_cfg['dry_duration'])}hr"
            a_cal_raw = add_cal_datasets[i][0].get('raw_data', []) if i < len(add_cal_datasets) else []
            a_val_raw = add_val_datasets[i] if i < len(add_val_datasets) else []
            ds_point_map[add_label] = (a_cal_raw, a_val_raw)

        iteration_ok = False
        for ds_label_full, ds_result in results_per_ds.items():
            if ds_result['n_successful'] == 0:
                continue

            dry_dur = ds_result['dry_duration']
            short_label = f"{int(dry_dur)}hr" if dry_dur == int(dry_dur) else f"{dry_dur}hr"

            ds_cal_pts, ds_val_pts = ds_point_map.get(short_label, ([], []))

            if ds_val_pts:
                ds_metrics = _compute_validation_metrics(
                    ds_result['emc_samples'], ds_val_pts
                )
                ds_metrics['ds_label'] = short_label
                all_metrics.append(ds_metrics)

            if ds_val_pts:
                pred_vs_obs_val = {'ds_label': short_label}
                for zone in ['unsaturated', 'saturated']:
                    pred_vs_obs_val[zone] = {}
                    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                        model_vals = ds_result['emc_samples'][zone].get(sp, [])
                        obs_vals = [dp[zone][sp] for dp in ds_val_pts]
                        if model_vals and obs_vals:
                            pred_vs_obs_val[zone][sp] = {
                                'predicted_mean': float(np.mean(model_vals)),
                                'predicted_ci_low': float(np.percentile(model_vals, 2.5)),
                                'predicted_ci_high': float(np.percentile(model_vals, 97.5)),
                                'observed': [float(o) for o in obs_vals],
                            }
                all_pred_vs_obs['validation'].append(pred_vs_obs_val)

            if ds_cal_pts:
                pred_vs_obs_cal = {'ds_label': short_label}
                for zone in ['unsaturated', 'saturated']:
                    pred_vs_obs_cal[zone] = {}
                    for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                        model_vals = ds_result['emc_samples'][zone].get(sp, [])
                        obs_vals = [dp[zone][sp] for dp in ds_cal_pts]
                        if model_vals and obs_vals:
                            pred_vs_obs_cal[zone][sp] = {
                                'predicted_mean': float(np.mean(model_vals)),
                                'predicted_ci_low': float(np.percentile(model_vals, 2.5)),
                                'predicted_ci_high': float(np.percentile(model_vals, 97.5)),
                                'observed': [float(o) for o in obs_vals],
                            }
                all_pred_vs_obs['calibration'].append(pred_vs_obs_cal)

            iteration_ok = True

        if not iteration_ok:
            n_failed += 1
            continue

        all_calibrated_params['stage1'].append(model_b.stage1_result['best_params'].copy())
        all_calibrated_params['stage2'].append(model_b.stage2_result['best_params'].copy())
        combined = model_b.get_combined_params()
        if combined is not None:
            all_calibrated_params['combined_10'].append(combined.copy())

        n_successful += 1

        for ds_m in all_metrics[-len(results_per_ds):]:
            ds_lbl = ds_m.get('ds_label', '?')
            for zone in ['unsaturated', 'saturated']:
                zone_short = 'USZ' if zone == 'unsaturated' else 'SZ'
                for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                    m = ds_m[zone].get(sp)
                    if m:
                        print(f"  [{ds_lbl}] {zone_short} {sp}: RMSE={m['RMSE']:.3f}, "
                              f"PBIAS={m['PBIAS']:.1f}%, RE={m['RE_mean']:.1f}%, "
                              f"Cov={m['coverage_95']:.2f}")

        print(f"  ✓ Iteration {b+1} complete ({n_successful} successful / {n_failed} failed)")

    print(f"\n{'='*80}")
    print(f"BOOTSTRAP VALIDATION RESULTS ({n_successful}/{n_bootstrap} successful)")
    print(f"{'='*80}")

    if n_successful == 0:
        print("ERROR: No successful bootstrap iterations")
        return None

    ds_labels_found = sorted(set(m.get('ds_label', 'primary') for m in all_metrics))

    agg_metrics = {}
    for ds_lbl in ds_labels_found:
        ds_metrics_list = [m for m in all_metrics if m.get('ds_label', 'primary') == ds_lbl]
        agg_metrics[ds_lbl] = {}

        for zone in ['unsaturated', 'saturated']:
            agg_metrics[ds_lbl][zone] = {}
            zone_short = 'USZ' if zone == 'unsaturated' else 'SZ'

            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                rmse_vals = [m[zone][sp]['RMSE'] for m in ds_metrics_list
                             if sp in m[zone]]
                pbias_vals = [m[zone][sp]['PBIAS'] for m in ds_metrics_list
                              if sp in m[zone]]
                re_vals = [m[zone][sp]['RE_mean'] for m in ds_metrics_list
                           if sp in m[zone]]
                cov_vals = [m[zone][sp]['coverage_95'] for m in ds_metrics_list
                            if sp in m[zone]]

                if not rmse_vals:
                    continue

                agg = {
                    'RMSE_mean': np.mean(rmse_vals),
                    'RMSE_std': np.std(rmse_vals),
                    'RMSE_median': np.median(rmse_vals),
                    'PBIAS_mean': np.mean(pbias_vals),
                    'PBIAS_std': np.std(pbias_vals),
                    'PBIAS_median': np.median(pbias_vals),
                    'RE_mean': np.mean(re_vals),
                    'RE_std': np.std(re_vals),
                    'coverage_mean': np.mean(cov_vals),
                    'coverage_std': np.std(cov_vals),
                    'n_iterations': len(rmse_vals),
                    'RMSE_all': rmse_vals,
                    'PBIAS_all': pbias_vals,
                    'RE_all': re_vals,
                    'coverage_all': cov_vals
                }
                agg_metrics[ds_lbl][zone][sp] = agg

                satisfactory = "|PBIAS| < 25%" if abs(agg['PBIAS_mean']) < 25 else "|PBIAS| >= 25%"
                print(f"\n  [{ds_lbl}] {zone_short} {sp} (n={agg['n_iterations']}):")
                print(f"    RMSE:     {agg['RMSE_mean']:.3f} ± {agg['RMSE_std']:.3f} mg/L "
                      f"(median: {agg['RMSE_median']:.3f})")
                print(f"    PBIAS:    {agg['PBIAS_mean']:.1f} ± {agg['PBIAS_std']:.1f}% "
                      f"(median: {agg['PBIAS_median']:.1f}%) [{satisfactory}]")
                print(f"    RE:       {agg['RE_mean']:.1f} ± {agg['RE_std']:.1f}%")
                print(f"    Coverage: {agg['coverage_mean']:.2f} ± {agg['coverage_std']:.2f}")

    if all_acceptance_rates['stage1']:
        print(f"\n  Stage 1 acceptance rate: "
              f"{np.mean(all_acceptance_rates['stage1']):.3f} ± "
              f"{np.std(all_acceptance_rates['stage1']):.3f}")
    if all_acceptance_rates['stage2']:
        print(f"  Stage 2 acceptance rate: "
              f"{np.mean(all_acceptance_rates['stage2']):.3f} ± "
              f"{np.std(all_acceptance_rates['stage2']):.3f}")

    result = {
        'n_bootstrap': n_bootstrap,
        'n_successful': n_successful,
        'n_failed': n_failed,
        'cal_fraction': cal_fraction,
        'resample_method': resample_method,
        'aggregated_metrics': agg_metrics,
        'all_metrics': all_metrics,
        'acceptance_rates': all_acceptance_rates,
        'all_pred_vs_obs': all_pred_vs_obs,
        'all_calibrated_params': all_calibrated_params,
        'all_posterior_samples': all_posterior_samples
    }

    if output_dir:
        save_bootstrap_report(result, output_dir)
        save_bootstrap_csvs(result, exp_data, output_dir)
        plot_bootstrap_results(result, output_dir, config=config, exp_data=exp_data)

    return result

def save_bootstrap_report(bootstrap_result, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, 'bootstrap_validation_report.txt')
    agg = bootstrap_result['aggregated_metrics']

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("BOOTSTRAP VALIDATION REPORT\n")
        f.write("Hybrid Two-Stage MCMC Calibration\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write(f"Bootstrap iterations: {bootstrap_result['n_bootstrap']}\n")
        f.write(f"Successful iterations: {bootstrap_result['n_successful']}\n")
        f.write(f"Failed iterations: {bootstrap_result['n_failed']}\n")
        f.write(f"Calibration/Validation split: "
                f"{bootstrap_result['cal_fraction']*100:.0f}/"
                f"{(1-bootstrap_result['cal_fraction'])*100:.0f}%\n")
        f.write(f"Stratification: USZ NH4-N tertiles\n\n")

        acc = bootstrap_result['acceptance_rates']
        if acc['stage1']:
            f.write(f"Stage 1 acceptance rate: "
                    f"{np.mean(acc['stage1']):.3f} ± {np.std(acc['stage1']):.3f}\n")
        if acc['stage2']:
            f.write(f"Stage 2 acceptance rate: "
                    f"{np.mean(acc['stage2']):.3f} ± {np.std(acc['stage2']):.3f}\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("PERFORMANCE METRICS (mean ± std across bootstrap iterations)\n")
        f.write("-" * 80 + "\n\n")

        f.write(f"{'Zone':<6} {'Dataset':<8} {'Species':<10} {'RMSE (mg/L)':<18} {'PBIAS (%)':<18} "
                f"{'RE (%)':<18} {'Coverage':<16} {'Rating':<12}\n")
        f.write("-" * 110 + "\n")

        for ds_lbl in sorted(agg.keys()):
            for zone in ['unsaturated', 'saturated']:
                zone_short = 'USZ' if zone == 'unsaturated' else 'SZ'
                for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                    m = agg[ds_lbl][zone].get(sp) if zone in agg[ds_lbl] else None
                    if m is None:
                        continue
                    rating = "Satisfactory" if abs(m['PBIAS_mean']) < 25 else "Unsatisfactory"
                    f.write(f"{zone_short:<6} {ds_lbl:<8} {sp:<10} "
                            f"{m['RMSE_mean']:.3f} ± {m['RMSE_std']:.3f}   "
                            f"{m['PBIAS_mean']:+.1f} ± {m['PBIAS_std']:.1f}   "
                            f"{m['RE_mean']:.1f} ± {m['RE_std']:.1f}     "
                            f"{m['coverage_mean']:.2f} ± {m['coverage_std']:.2f}  "
                            f"{rating}\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("NOTES\n")
        f.write("-" * 80 + "\n")
        f.write("- RMSE: Root Mean Square Error (concentration units, lower is better)\n")
        f.write("- PBIAS: Percent Bias (±%, closer to 0 is better; "
                "satisfactory if |PBIAS| < 25%)\n")
        f.write("- RE: Mean Relative Error (%)\n")
        f.write("- Coverage: Proportion of validation observations within "
                "ensemble 95% credible interval\n")
        f.write("- Rating per Moriasi et al. (2015) criteria for nitrogen species\n")
        f.write("- Two-stage calibration: Stage 1 (SZ batch reactor, 5 params) + "
                "Stage 2 (USZ kinetics via spin-up, 5 params)\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF BOOTSTRAP VALIDATION REPORT\n")
        f.write("=" * 80 + "\n")

    print(f"Saved: bootstrap_validation_report.txt")

    csv_rows = []
    for i, metrics in enumerate(bootstrap_result['all_metrics']):
        ds_lbl = metrics.get('ds_label', 'primary')
        for zone in ['unsaturated', 'saturated']:
            zone_short = 'USZ' if zone == 'unsaturated' else 'SZ'
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                m = metrics[zone].get(sp)
                if m:
                    csv_rows.append({
                        'iteration': i + 1,
                        'dataset': ds_lbl,
                        'zone': zone_short,
                        'species': sp,
                        'RMSE': m['RMSE'],
                        'PBIAS': m['PBIAS'],
                        'RE_mean': m['RE_mean'],
                        'coverage_95': m['coverage_95'],
                        'model_mean': m['model_mean'],
                        'obs_mean': m['obs_mean'],
                        'n_obs': m['n_obs']
                    })

    if csv_rows:
        df = pd.DataFrame(csv_rows)
        csv_path = os.path.join(output_dir, 'bootstrap_validation_metrics.csv')
        df.to_csv(csv_path, index=False)
        print(f"Saved: bootstrap_validation_metrics.csv")

def _plot_bootstrap_1to1_combined(all_pred_vs_obs, n_success, output_dir,
                                  config=None, exp_data=None):
    os.makedirs(output_dir, exist_ok=True)

    ds_labels_in_pvo = sorted(set(
        pvo.get('ds_label', 'primary')
        for pvo_list in all_pred_vs_obs.values()
        for pvo in pvo_list
    ))

    base_style = {
        ('unsaturated', 'NH4_N'): {'color': '#D32F2F', 'label': 'USZ NH₄-N'},
        ('unsaturated', 'NO2_N'): {'color': '#FF9800', 'label': 'USZ NO₂-N'},
        ('unsaturated', 'NO3_N'): {'color': '#4CAF50', 'label': 'USZ NO₃-N'},
        ('saturated',   'NH4_N'): {'color': '#1565C0', 'label': 'SZ NH₄-N'},
        ('saturated',   'NO2_N'): {'color': '#7B1FA2', 'label': 'SZ NO₂-N'},
        ('saturated',   'NO3_N'): {'color': '#00838F', 'label': 'SZ NO₃-N'},
    }
    sp_markers = {'NH4_N': 'o', 'NO2_N': 's', 'NO3_N': 'D'}

    ds_size = {}
    ds_edge_width = {}
    for i, dl in enumerate(ds_labels_in_pvo):
        ds_size[dl] = 70 if i == 0 else 50
        ds_edge_width[dl] = 0.4 if i == 0 else 1.0

    fig, ax = plt.subplots(figsize=(10, 10))
    all_vals = []

    for dl in ds_labels_in_pvo:
        sz = ds_size.get(dl, 60)
        ew = ds_edge_width.get(dl, 0.5)

        for (zone, sp), style in base_style.items():
            pred_list, obs_list = [], []
            for pvo in all_pred_vs_obs.get('calibration', []):
                if pvo.get('ds_label', 'primary') != dl:
                    continue
                if zone in pvo and sp in pvo[zone]:
                    d = pvo[zone][sp]
                    pred_list.append(d['predicted_mean'])
                    obs_list.append(float(np.mean(d['observed'])))
            if pred_list:
                ax.scatter(obs_list, pred_list, c=style['color'],
                          marker=sp_markers[sp],
                          s=sz, alpha=0.65, edgecolors='black', linewidth=ew,
                          label=f"{style['label']} {dl} (Cal)", zorder=5)
                all_vals.extend(pred_list + obs_list)

        for (zone, sp), style in base_style.items():
            pred_list, obs_list = [], []
            for pvo in all_pred_vs_obs.get('validation', []):
                if pvo.get('ds_label', 'primary') != dl:
                    continue
                if zone in pvo and sp in pvo[zone]:
                    d = pvo[zone][sp]
                    pred_list.append(d['predicted_mean'])
                    obs_list.append(float(np.mean(d['observed'])))
            if pred_list:
                ax.scatter(obs_list, pred_list, c='none',
                          marker=sp_markers[sp],
                          s=sz + 20, alpha=0.75, edgecolors=style['color'],
                          linewidth=1.8,
                          label=f"{style['label']} {dl} (Val)", zorder=6)
                all_vals.extend(pred_list + obs_list)

    if all_vals:
        lim_max = max(all_vals) * 1.15
    else:
        lim_max = 20.0
    ax.plot([0, lim_max], [0, lim_max], 'k-', linewidth=2.0, alpha=0.8,
            label='1:1 line', zorder=3)
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)

    ds_str = ' + '.join(ds_labels_in_pvo)
    ax.set_xlabel('Observed (mg/L)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Predicted (mg/L)', fontsize=13, fontweight='bold')
    ax.set_title(f'Bootstrap Validation: Combined 1:1 Comparison ({ds_str})\n'
                 f'All Species × Zones (N = {n_success} iterations)\n'
                 f'Filled = Calibration, Open = Validation',
                 fontsize=13, fontweight='bold')

    ax.legend(fontsize=6, loc='upper left', ncol=2,
              framealpha=0.9, edgecolor='gray', columnspacing=1.0, handletextpad=0.5)
    ax.tick_params(axis='both', labelsize=11)

    plt.tight_layout()
    filepath = os.path.join(output_dir, 'bootstrap_1to1_combined.png')
    apply_bold_ticks(plt.gcf())
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: bootstrap_1to1_combined.png")

def plot_bootstrap_results(bootstrap_result, output_dir, config=None, exp_data=None):
    os.makedirs(output_dir, exist_ok=True)
    all_pred_vs_obs = bootstrap_result.get('all_pred_vs_obs', {})
    all_params = bootstrap_result.get('all_calibrated_params', {})
    n_success = bootstrap_result['n_successful']

    species = ['NH4_N', 'NO2_N', 'NO3_N']
    species_titles = {'NH4_N': 'NH₄-N', 'NO2_N': 'NO₂-N', 'NO3_N': 'NO₃-N'}
    zone_labels = {'unsaturated': 'USZ', 'saturated': 'SZ'}

    ds_labels_in_pvo = sorted(set(
        pvo.get('ds_label', 'primary')
        for pvo_list in all_pred_vs_obs.values()
        for pvo in pvo_list
    ))
    ds_style = {}
    marker_pool = ['o', 'D', '^', 'v']
    color_pool_cal = ['#2E7D32', '#E65100']
    color_pool_val = ['#D32F2F', '#7B1FA2']
    for i, dl in enumerate(ds_labels_in_pvo):
        ds_style[dl] = {
            'marker': marker_pool[i % len(marker_pool)],
            'cal_color': color_pool_cal[i % len(color_pool_cal)],
            'val_color': color_pool_val[i % len(color_pool_val)],
        }

    fig, axes = plt.subplots(2, 3, figsize=(20, 16))
    fig.subplots_adjust(hspace=0.50, wspace=0.35)
    ds_str = ' + '.join(ds_labels_in_pvo) if ds_labels_in_pvo else ''
    fig.suptitle(f'Bootstrap Validation: 1:1 Comparison ({ds_str})\n'
                 f'Calibration (70%) vs Validation (30%), N = {n_success} iterations',
                 fontsize=14, fontweight='bold')

    for row, zone in enumerate(['unsaturated', 'saturated']):
        for col, sp in enumerate(species):
            ax = axes[row, col]
            all_vals_ax = []

            for dl in ds_labels_in_pvo:
                sty = ds_style[dl]

                cal_pred, cal_obs = [], []
                for pvo in all_pred_vs_obs.get('calibration', []):
                    if pvo.get('ds_label', 'primary') != dl:
                        continue
                    if zone in pvo and sp in pvo[zone]:
                        d = pvo[zone][sp]
                        cal_pred.append(d['predicted_mean'])
                        cal_obs.append(float(np.mean(d['observed'])))

                val_pred, val_obs = [], []
                for pvo in all_pred_vs_obs.get('validation', []):
                    if pvo.get('ds_label', 'primary') != dl:
                        continue
                    if zone in pvo and sp in pvo[zone]:
                        d = pvo[zone][sp]
                        val_pred.append(d['predicted_mean'])
                        val_obs.append(float(np.mean(d['observed'])))

                cal_pred = np.array(cal_pred) if cal_pred else np.array([])
                cal_obs = np.array(cal_obs) if cal_obs else np.array([])
                val_pred = np.array(val_pred) if val_pred else np.array([])
                val_obs = np.array(val_obs) if val_obs else np.array([])

                if len(cal_obs) > 0:
                    ax.scatter(cal_obs, cal_pred,
                              c=sty['cal_color'], marker=sty['marker'], s=50, alpha=0.6,
                              edgecolors='black', linewidth=0.3,
                              label=f'{dl} Cal (n={len(cal_obs)})', zorder=5)
                    all_vals_ax.extend(list(cal_obs) + list(cal_pred))

                if len(val_obs) > 0:
                    ax.scatter(val_obs, val_pred,
                              c='none', marker=sty['marker'], s=60, alpha=0.7,
                              edgecolors=sty['val_color'], linewidth=1.2,
                              label=f'{dl} Val (n={len(val_obs)})', zorder=6)
                    all_vals_ax.extend(list(val_obs) + list(val_pred))

            if not all_vals_ax:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(f'{zone_labels[zone]}: {species_titles[sp]}')
                continue

            lim_max = max(all_vals_ax) * 1.2
            if sp == 'NH4_N':
                if zone == 'unsaturated':
                    lim_max = max(lim_max, 35)
                elif zone == 'saturated':
                    lim_max = max(lim_max, 15)

            ax.plot([0, lim_max], [0, lim_max], 'k--',
                    linewidth=1.5, alpha=0.7, label='1:1 line')
            ax.set_xlim(0, lim_max)
            ax.set_ylim(0, lim_max)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlabel('Observed (mg/L)', fontsize=10)
            ax.set_ylabel('Predicted (mg/L)', fontsize=10)
            ax.set_title(f'{zone_labels[zone]}: {species_titles[sp]}', fontsize=12,
                         fontweight='bold')
            ax.legend(fontsize=7, loc='upper left')

    plt.tight_layout(pad=3.0, rect=[0, 0.02, 1, 0.94])
    filepath = os.path.join(output_dir, 'bootstrap_1to1.png')
    apply_bold_ticks(plt.gcf())
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: bootstrap_1to1.png")

    _plot_bootstrap_1to1_combined(all_pred_vs_obs, n_success, output_dir,
                                  config=config, exp_data=exp_data)

    combined_params = all_params.get('combined_10', [])
    if not combined_params or len(combined_params) < 3:
        print("WARNING: Insufficient bootstrap iterations for parameter box plots")
        return

    param_matrix = np.array(combined_params)  # shape (n_success, 10)

    param_names = [
        'k_nit1_uns', 'k_nit1_sat',
        'k_nit2_uns', 'k_nit2_sat',
        'k_den1_uns', 'k_den1_sat',
        'k_den2_uns', 'k_den2_sat',
        'k_anammox_uns', 'k_anammox_sat',
    ]
    display_names = [
        'k_nit1\nUSZ', 'k_nit1\nSZ',
        'k_nit2\nUSZ', 'k_nit2\nSZ',
        'k_den1\nUSZ', 'k_den1\nSZ',
        'k_den2\nUSZ', 'k_den2\nSZ',
        'k_anx\nUSZ', 'k_anx\nSZ',
    ]

    fig, ax = plt.subplots(figsize=(16, 7))
    fig.suptitle(f'Bootstrap Validation: Calibrated Rate Constants\n'
                 f'(N = {len(combined_params)} iterations, 70/30 stratified split)',
                 fontsize=14, fontweight='bold')

    kinetic_data = [param_matrix[:, i] for i in range(10)]
    bp = ax.boxplot(kinetic_data, labels=display_names[:10], patch_artist=True,
                    medianprops={'color': 'black', 'linewidth': 2},
                    whiskerprops={'linewidth': 1.2},
                    flierprops={'markersize': 4, 'alpha': 0.5})

    for i, patch in enumerate(bp['boxes']):
        if i % 2 == 0:  # USZ (even indices)
            patch.set_facecolor('#2E7D32')
            patch.set_alpha(0.5)
        else:  # SZ (odd indices)
            patch.set_facecolor('#1565C0')
            patch.set_alpha(0.5)

    for x in [2.5, 4.5, 6.5, 8.5]:
        ax.axvline(x, color='gray', linestyle=':', alpha=0.4)

    group_labels = ['Nitrification\nStep 1', 'Nitrification\nStep 2',
                    'Denitrification\nStep 1', 'Denitrification\nStep 2', 'Anammox']
    group_centers = [1.5, 3.5, 5.5, 7.5, 9.5]
    y_top = ax.get_ylim()[1]
    for lbl, cx in zip(group_labels, group_centers):
        ax.text(cx, y_top * 0.95, lbl, ha='center', va='top',
                fontsize=8, fontstyle='italic', alpha=0.7)

    ax.set_ylabel('Rate Constant (d⁻¹)', fontsize=12)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2E7D32', alpha=0.5, label='USZ'),
                       Patch(facecolor='#1565C0', alpha=0.5, label='SZ')]
    ax.legend(handles=legend_elements, fontsize=10, loc='upper right')

    plt.tight_layout()
    filepath = os.path.join(output_dir, 'bootstrap_parameter_boxplots.png')
    apply_bold_ticks(plt.gcf())
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: bootstrap_parameter_boxplots.png")

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle(f'Bootstrap Validation: EMC Fit — Calibration & Validation\n'
                 f'(N = {n_success} iterations)',
                 fontsize=14, fontweight='bold')

    species_colors_list = ['#D32F2F', '#FF9800', '#1976D2']

    inflow_concs = {}
    if config is not None:
        inflow_cfg = config.get('inflow', {})
        inflow_concs = {
            'NH4_N': inflow_cfg.get('NH4_N', 0),
            'NO2_N': inflow_cfg.get('NO2_N', 0),
            'NO3_N': inflow_cfg.get('NO3_N', 0),
        }

    usz_emc_concs = {}
    if exp_data is not None:
        usz_avg = exp_data.get('averages', {}).get('unsaturated', {})
        usz_emc_concs = {
            'NH4_N': usz_avg.get('NH4_N', 0),
            'NO2_N': usz_avg.get('NO2_N', 0),
            'NO3_N': usz_avg.get('NO3_N', 0),
        }

    for row_idx, dataset_type in enumerate(['calibration', 'validation']):
        dataset_label = 'Calibration (70%)' if dataset_type == 'calibration' else 'Validation (30%)'
        pred_color_usz = '#2E7D32' if dataset_type == 'calibration' else '#66BB6A'
        pred_color_sz = '#1565C0' if dataset_type == 'calibration' else '#42A5F5'

        for col_idx, zone in enumerate(['unsaturated', 'saturated']):
            ax = axes[row_idx, col_idx]
            zone_short = 'USZ' if zone == 'unsaturated' else 'SZ'
            pred_color = pred_color_usz if zone == 'unsaturated' else pred_color_sz

            x_pos = np.arange(3)
            bar_width = 0.25

            obs_vals = []
            obs_stds = []
            pred_medians = []
            pred_q25 = []
            pred_q75 = []
            inflow_vals = []

            for sp_idx, sp in enumerate(species):
                iter_pred_means = []
                iter_obs_means = []
                iter_obs_raw_all = []
                for pvo in all_pred_vs_obs.get(dataset_type, []):
                    if zone in pvo and sp in pvo[zone]:
                        iter_pred_means.append(pvo[zone][sp]['predicted_mean'])
                        obs_this_iter = pvo[zone][sp]['observed']
                        iter_obs_means.append(float(np.mean(obs_this_iter)))
                        iter_obs_raw_all.extend(obs_this_iter)

                if iter_pred_means:
                    pred_medians.append(np.median(iter_pred_means))
                    pred_q25.append(np.percentile(iter_pred_means, 25))
                    pred_q75.append(np.percentile(iter_pred_means, 75))
                else:
                    pred_medians.append(0)
                    pred_q25.append(0)
                    pred_q75.append(0)

                if iter_obs_means:
                    obs_vals.append(np.median(iter_obs_means))
                    obs_stds.append(np.std(iter_obs_means))
                else:
                    obs_vals.append(0)
                    obs_stds.append(0)

                if zone == 'unsaturated':
                    inflow_vals.append(inflow_concs.get(sp, 0))
                else:
                    inflow_vals.append(usz_emc_concs.get(sp, 0))

            pred_arr = np.array(pred_medians)
            obs_arr = np.array(obs_vals)
            obs_std_arr = np.array(obs_stds)
            inflow_arr = np.array(inflow_vals)
            yerr_low = pred_arr - np.array(pred_q25)
            yerr_high = np.array(pred_q75) - pred_arr

            inflow_label = 'Inflow (raw)' if zone == 'unsaturated' else 'Inflow (=USZ EMC)'
            ax.bar(x_pos - bar_width, inflow_arr, bar_width,
                   label=inflow_label, color='#FFCDD2', alpha=0.8,
                   edgecolor='#D32F2F', linewidth=0.8)

            ax.bar(x_pos, obs_arr, bar_width,
                   yerr=obs_std_arr,
                   label='Observed (median ± σ across boots)', color='gray', alpha=0.6,
                   edgecolor='black', linewidth=0.5, capsize=4)

            ax.bar(x_pos + bar_width, pred_arr, bar_width,
                   yerr=[yerr_low, yerr_high],
                   label='Predicted (median ± IQR)', color=pred_color, alpha=0.6,
                   edgecolor='black', linewidth=0.5, capsize=4)

            ax.set_xticks(x_pos)
            ax.set_xticklabels([species_titles[sp] for sp in species])
            ax.set_ylabel('EMC (mg/L)', fontsize=11)
            ax.set_title(f'{dataset_label} — {zone_short} Zone',
                         fontsize=12, fontweight='bold')
            legend_loc = 'upper left' if zone == 'saturated' else 'upper right'
            ax.legend(fontsize=8, loc=legend_loc)

    plt.tight_layout(pad=2.5)
    filepath = os.path.join(output_dir, 'bootstrap_calibration_fit.png')
    apply_bold_ticks(plt.gcf())
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: bootstrap_calibration_fit.png")

def save_bootstrap_csvs(bootstrap_result, exp_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    all_params = bootstrap_result['all_calibrated_params']
    all_pvo = bootstrap_result['all_pred_vs_obs']

    param_names_10 = [
        'k_nit1_uns', 'k_nit1_sat', 'k_nit2_uns', 'k_nit2_sat',
        'k_den1_uns', 'k_den1_sat', 'k_den2_uns', 'k_den2_sat',
        'k_anammox_uns', 'k_anammox_sat'
    ]

    combined = all_params.get('combined_10', [])
    if combined:
        rows = []
        for i, params in enumerate(combined):
            row = {'iteration': i + 1}
            for j, name in enumerate(param_names_10):
                row[name] = params[j]
            rows.append(row)
        pd.DataFrame(rows).to_csv(
            os.path.join(output_dir, 'bootstrap_parameters_all.csv'), index=False)
        print("Saved: bootstrap_parameters_all.csv")

    if combined:
        param_matrix = np.array(combined)
        summary_rows = []
        for j, name in enumerate(param_names_10):
            vals = param_matrix[:, j]
            summary_rows.append({
                'Parameter': name,
                'Median': np.median(vals), 'Mean': np.mean(vals),
                'Std': np.std(vals),
                'CI_2.5%': np.percentile(vals, 2.5),
                'CI_25%': np.percentile(vals, 25),
                'CI_75%': np.percentile(vals, 75),
                'CI_97.5%': np.percentile(vals, 97.5),
                'N_iterations': len(vals)
            })
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(output_dir, 'bootstrap_parameters_summary.csv'), index=False)
        print("Saved: bootstrap_parameters_summary.csv")

    if combined:
        param_matrix = np.array(combined)
        final_row = {}
        for j, name in enumerate(param_names_10):
            final_row[name] = np.median(param_matrix[:, j])
        pd.DataFrame([final_row]).to_csv(
            os.path.join(output_dir, 'bootstrap_final_parameters.csv'), index=False)
        print("Saved: bootstrap_final_parameters.csv")

    scatter_rows = []
    for dataset_type in ['calibration', 'validation']:
        for i, pvo in enumerate(all_pvo.get(dataset_type, [])):
            ds_lbl = pvo.get('ds_label', 'primary')
            for zone in ['unsaturated', 'saturated']:
                zone_short = 'USZ' if zone == 'unsaturated' else 'SZ'
                for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                    if zone in pvo and sp in pvo[zone]:
                        d = pvo[zone][sp]
                        for obs_val in d['observed']:
                            scatter_rows.append({
                                'iteration': i + 1,
                                'hrt_dataset': ds_lbl,
                                'cal_val': dataset_type,
                                'zone': zone_short,
                                'species': sp,
                                'observed': obs_val,
                                'predicted_mean': d['predicted_mean'],
                                'predicted_ci_low': d['predicted_ci_low'],
                                'predicted_ci_high': d['predicted_ci_high']
                            })
    if scatter_rows:
        pd.DataFrame(scatter_rows).to_csv(
            os.path.join(output_dir, 'bootstrap_predicted_vs_observed.csv'), index=False)
        print("Saved: bootstrap_predicted_vs_observed.csv")

    metric_rows = []
    for i, metrics in enumerate(bootstrap_result.get('all_metrics', [])):
        ds_lbl = metrics.get('ds_label', 'primary')
        for zone in ['unsaturated', 'saturated']:
            zone_short = 'USZ' if zone == 'unsaturated' else 'SZ'
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                m = metrics[zone].get(sp)
                if m:
                    metric_rows.append({
                        'iteration': i + 1, 'dataset': ds_lbl,
                        'zone': zone_short, 'species': sp,
                        'RMSE': m['RMSE'], 'PBIAS': m['PBIAS'],
                        'RE_mean': m['RE_mean'], 'coverage_95': m['coverage_95'],
                        'model_mean': m['model_mean'], 'obs_mean': m['obs_mean'],
                        'n_obs': m['n_obs']
                    })
    if metric_rows:
        pd.DataFrame(metric_rows).to_csv(
            os.path.join(output_dir, 'bootstrap_validation_metrics.csv'), index=False)
        print("Saved: bootstrap_validation_metrics.csv")

    posterior_samples = bootstrap_result.get('all_posterior_samples', {})
    sz_samples_list = posterior_samples.get('stage1', [])
    usz_samples_list = posterior_samples.get('stage2', [])
    if sz_samples_list and usz_samples_list:
        post_rows = []
        sz_names = ['k_nit1_sat', 'k_nit2_sat', 'k_den1_sat', 'k_den2_sat', 'k_anammox_sat']
        usz_names = ['k_nit1_uns', 'k_nit2_uns', 'k_den1_uns', 'k_den2_uns', 'k_anammox_uns']

        for boot_idx, (sz_block, usz_block) in enumerate(zip(sz_samples_list, usz_samples_list)):
            for sample_idx in range(len(sz_block)):
                row = {'bootstrap_iteration': boot_idx + 1, 'sample_idx': sample_idx}
                for j, name in enumerate(sz_names):
                    row[name] = sz_block[sample_idx, j]
                for j, name in enumerate(usz_names):
                    row[name] = usz_block[sample_idx, j]
                post_rows.append(row)

        pd.DataFrame(post_rows).to_csv(
            os.path.join(output_dir, 'bootstrap_pooled_posteriors.csv'), index=False)
        print(f"Saved: bootstrap_pooled_posteriors.csv ({len(post_rows)} samples)")

def plot_mcmc_uncertainty_timeseries(bootstrap_result, model_template, output_dir,
                                     n_draws=500):
    os.makedirs(output_dir, exist_ok=True)

    posterior_samples = bootstrap_result.get('all_posterior_samples', {})
    sz_samples_list = posterior_samples.get('stage1', [])
    usz_samples_list = posterior_samples.get('stage2', [])

    if not sz_samples_list or not usz_samples_list:
        print("WARNING: No posterior samples saved for MCMC uncertainty plot")
        return

    sz_pool = np.vstack(sz_samples_list)
    usz_pool = np.vstack(usz_samples_list)
    n_total = min(len(sz_pool), len(usz_pool))

    n_draws_actual = min(n_draws, n_total)
    draw_idx = np.random.choice(n_total, n_draws_actual, replace=False)

    print(f"\nRunning MCMC uncertainty time series ({n_draws_actual} draws "
          f"from {n_total} pooled posterior samples)...")

    if not hasattr(model_template, 'calibration_data'):
        print("WARNING: Model not set up for simulation. Skipping time series.")
        return

    wet1_results, dry_results, wet2_results = [], [], []
    for idx in tqdm(draw_idx, desc="MCMC uncertainty"):
        sz = sz_pool[idx]
        usz = usz_pool[idx]
        result = model_template.simulate_wet_dry_wet(sz, usz)
        if result is None:
            continue
        try:
            wet1_results.append(result['wet1_result']['results'])
            dry_results.append(result['dry_result'])
            wet2_results.append(result['wet2_result']['results'])
        except (KeyError, TypeError):
            continue

    n_ok = len(dry_results)
    if n_ok < 10:
        print("WARNING: Too few successful simulations for MCMC uncertainty plot")
        return
    print(f"  Successful draws: {n_ok}/{n_draws_actual}")

    ensemble_result = {
        'wet1_results': wet1_results,
        'dry_results': dry_results,
        'wet2_results': wet2_results,
        'n_successful': n_ok,
    }

    exp_data = getattr(model_template, 'exp_data', None)
    plot_full_cycle_dynamics(ensemble_result, exp_data, output_dir)

def aggregate_bootstrap_to_model(model, bootstrap_result):
    all_params = bootstrap_result['all_calibrated_params']
    posterior_samples = bootstrap_result.get('all_posterior_samples', {})

    s1_medians = all_params.get('stage1', [])
    s2_medians = all_params.get('stage2', [])

    if not s1_medians or not s2_medians:
        print("WARNING: Cannot aggregate bootstrap — no calibrated params")
        return False

    s1_best = np.median(np.array(s1_medians), axis=0)
    s2_best = np.median(np.array(s2_medians), axis=0)

    sz_samples_list = posterior_samples.get('stage1', [])
    usz_samples_list = posterior_samples.get('stage2', [])

    if sz_samples_list:
        sz_chain = np.vstack(sz_samples_list)
    else:
        sz_chain = np.array(s1_medians)

    if usz_samples_list:
        usz_chain = np.vstack(usz_samples_list)
    else:
        usz_chain = np.array(s2_medians)

    acc_s1 = bootstrap_result['acceptance_rates'].get('stage1', [0.3])
    acc_s2 = bootstrap_result['acceptance_rates'].get('stage2', [0.3])

    model.stage1_result = {
        'chain_physical': sz_chain,
        'chain_unit': sz_chain,  # Approximate
        'll_chain': np.zeros(len(sz_chain)),
        'acceptance_rate': np.mean(acc_s1),
        'best_params': s1_best
    }
    model.stage2_result = {
        'chain_physical': usz_chain,
        'chain_unit': usz_chain,  # Approximate
        'll_chain': np.zeros(len(usz_chain)),
        'acceptance_rate': np.mean(acc_s2),
        'best_params': s2_best
    }

    for ds in model.all_datasets:
        usz_emc = ds['exp_data']['averages']['unsaturated']
        ds['_sz_batch_ic'] = {
            'NH4_N': usz_emc['NH4_N'], 'NO2_N': usz_emc['NO2_N'],
            'NO3_N': usz_emc['NO3_N'],
            'COD': model.default_cod_values['unsaturated'],
            'O2': model.default_do_values['unsaturated']
        }
        batch_result = model.simulate_sz_batch(s1_best, ds['_sz_batch_ic'], ds['dry_duration'])
        if batch_result is not None:
            ds['_sz_end_of_dry'] = batch_result['final_state_sz']

    model._sz_batch_ic = model.all_datasets[0]['_sz_batch_ic']
    model._sz_end_of_dry = model.all_datasets[0].get('_sz_end_of_dry')

    print(f"  Model updated with bootstrap aggregated parameters:")
    print(f"    SZ params (median of {len(s1_medians)} iterations): "
          f"{', '.join(f'{v:.4f}' for v in s1_best)}")
    print(f"    USZ params (median of {len(s2_medians)} iterations): "
          f"{', '.join(f'{v:.4f}' for v in s2_best)}")
    print(f"    Pooled posterior chains: SZ={len(sz_chain)}, USZ={len(usz_chain)}")
    return True

def _sa_model_evaluator(model, param_matrix, output_keys=None):
    if output_keys is None:
        output_keys = ['USZ_NH4_N', 'USZ_NO2_N', 'USZ_NO3_N',
                        'SZ_NH4_N', 'SZ_NO2_N', 'SZ_NO3_N']

    results = {k: [] for k in output_keys}
    n_fail = 0

    for i in tqdm(range(len(param_matrix)), desc="SA model evaluations"):
        out = model.evaluate_for_sensitivity(param_matrix[i])
        if out is None:
            n_fail += 1
            for k in output_keys:
                results[k].append(np.nan)
        else:
            for k in output_keys:
                results[k].append(out.get(k, np.nan))

    for k in output_keys:
        results[k] = np.array(results[k])

    if n_fail > 0:
        print(f"  SA evaluation failures: {n_fail}/{len(param_matrix)}")

    return results

def run_oat_sensitivity(model, output_dir, perturbation=0.10):
    os.makedirs(output_dir, exist_ok=True)

    combined = model.get_combined_params()
    if combined is None:
        print("ERROR: Combined parameters not available for OAT SA")
        return None

    param_names = list(model.ALL_PARAM_NAMES)
    n_params = len(param_names)
    output_keys = ['USZ_NH4_N', 'USZ_NO2_N', 'USZ_NO3_N',
                    'SZ_NH4_N', 'SZ_NO2_N', 'SZ_NO3_N']

    baseline = model.evaluate_for_sensitivity(combined)
    if baseline is None:
        print("ERROR: Baseline evaluation failed")
        return None

    print(f"\n--- OAT Sensitivity Analysis (perturbation = ±{perturbation*100:.0f}%) ---")
    print(f"Baseline EMC: {', '.join(f'{k}={v:.3f}' for k, v in baseline.items())}")

    sensitivity = {ok: np.zeros(n_params) for ok in output_keys}

    for i in range(n_params):
        params_up = combined.copy()
        params_up[i] *= (1.0 + perturbation)

        params_down = combined.copy()
        params_down[i] *= (1.0 - perturbation)

        out_up = model.evaluate_for_sensitivity(params_up)
        out_down = model.evaluate_for_sensitivity(params_down)

        for ok in output_keys:
            y_base = baseline[ok]
            if out_up is not None and out_down is not None and y_base > 1e-10:
                dy = out_up[ok] - out_down[ok]
                dx = 2.0 * perturbation * combined[i]
                sensitivity[ok][i] = (dy / y_base) / (dx / combined[i]) if combined[i] > 1e-10 else 0.0
            else:
                sensitivity[ok][i] = 0.0

    oat_df = pd.DataFrame({'Parameter': param_names})
    for ok in output_keys:
        oat_df[f'S_{ok}'] = sensitivity[ok]
    oat_df.to_csv(os.path.join(output_dir, 'oat_sensitivity.csv'), index=False)
    print("Saved: oat_sensitivity.csv")

    plot_oat_tornado(param_names, sensitivity, output_keys, output_dir)

    return {'sensitivity': sensitivity, 'baseline': baseline}

def plot_oat_tornado(param_names, sensitivity, output_keys, output_dir):
    output_titles = {
        'USZ_NH4_N': 'USZ NH₄-N', 'USZ_NO2_N': 'USZ NO₂-N', 'USZ_NO3_N': 'USZ NO₃-N',
        'SZ_NH4_N': 'SZ NH₄-N', 'SZ_NO2_N': 'SZ NO₂-N', 'SZ_NO3_N': 'SZ NO₃-N'
    }

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes_flat = axes.flatten()

    for idx, ok in enumerate(output_keys):
        ax = axes_flat[idx]
        vals = sensitivity[ok]
        abs_vals = np.abs(vals)
        sort_idx = np.argsort(abs_vals)

        sorted_names = [param_names[j] for j in sort_idx]
        sorted_vals = vals[sort_idx]
        colors = ['#D32F2F' if v < 0 else '#1976D2' for v in sorted_vals]

        y_pos = np.arange(len(sorted_names))
        ax.barh(y_pos, sorted_vals, color=colors, edgecolor='white', height=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_names, fontsize=8)
        ax.set_xlabel('Normalised Sensitivity  (∂Y/Y)/(∂X/X)', fontsize=9)
        ax.set_title(output_titles.get(ok, ok), fontsize=11, fontweight='bold')
        ax.axvline(0, color='black', linewidth=0.8)

    plt.suptitle('ONE-AT-A-TIME (OAT) SENSITIVITY ANALYSIS\n'
                 '(Blue = positive effect, Red = negative effect)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'oat_tornado.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: oat_tornado.png")

def run_morris_sensitivity(model, output_dir, n_trajectories=20, n_levels=4):
    from SALib.sample import morris as morris_sample
    from SALib.analyze import morris as morris_analyze

    os.makedirs(output_dir, exist_ok=True)

    param_names, bounds = model.get_sensitivity_bounds()

    problem = {
        'num_vars': len(param_names),
        'names': param_names,
        'bounds': bounds
    }

    print(f"\n--- Morris Elementary Effects (r={n_trajectories}, levels={n_levels}) ---")
    print(f"Parameters: {len(param_names)}, Trajectories: {n_trajectories}")
    total_evals = n_trajectories * (len(param_names) + 1)
    print(f"Total model evaluations: {total_evals}")

    X = morris_sample.sample(problem, N=n_trajectories, num_levels=n_levels)
    print(f"Sample matrix shape: {X.shape}")

    output_keys = ['USZ_NH4_N', 'USZ_NO2_N', 'USZ_NO3_N',
                    'SZ_NH4_N', 'SZ_NO2_N', 'SZ_NO3_N']
    Y_dict = _sa_model_evaluator(model, X, output_keys)

    morris_results = {}
    for ok in output_keys:
        Y = Y_dict[ok]
        valid = np.isfinite(Y)
        if valid.sum() < len(param_names) + 1:
            print(f"  WARNING: Too few valid evaluations for {ok} ({valid.sum()}), skipping.")
            continue

        Y_clean = Y.copy()
        Y_clean[~valid] = np.nanmedian(Y)

        try:
            si = morris_analyze.analyze(problem, X, Y_clean,
                                         num_resamples=1000,
                                         print_to_console=False)
            morris_results[ok] = si
        except Exception as e:
            print(f"  WARNING: Morris analysis failed for {ok}: {e}")

    if not morris_results:
        print("ERROR: All Morris analyses failed")
        return None

    for ok, si in morris_results.items():
        df = pd.DataFrame({
            'Parameter': param_names,
            'mu': si['mu'],
            'mu_star': si['mu_star'],
            'sigma': si['sigma']
        })
        fname = f'morris_{ok}.csv'
        df.to_csv(os.path.join(output_dir, fname), index=False)

    print("Saved: morris_*.csv files")

    plot_morris_results(param_names, morris_results, output_keys, output_dir)

    return morris_results

def plot_morris_results(param_names, morris_results, output_keys, output_dir):
    output_titles = {
        'USZ_NH4_N': 'USZ NH₄-N', 'USZ_NO2_N': 'USZ NO₂-N', 'USZ_NO3_N': 'USZ NO₃-N',
        'SZ_NH4_N': 'SZ NH₄-N', 'SZ_NO2_N': 'SZ NO₂-N', 'SZ_NO3_N': 'SZ NO₃-N'
    }

    n_plots = len(morris_results)
    n_cols = min(3, n_plots)
    n_rows = int(np.ceil(n_plots / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows))
    if n_plots == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)
    axes_flat = axes.flatten()

    for idx, ok in enumerate(morris_results.keys()):
        ax = axes_flat[idx]
        si = morris_results[ok]
        mu_star = si['mu_star']
        sigma = si['sigma']

        param_styles = {
            'k_nit1_uns': {'color': '#D32F2F', 'marker': 'o'},
            'k_nit1_sat': {'color': '#D32F2F', 'marker': 's'},
            'k_nit2_uns': {'color': '#FF9800', 'marker': 'o'},
            'k_nit2_sat': {'color': '#FF9800', 'marker': 's'},
            'k_den1_uns': {'color': '#4CAF50', 'marker': 'o'},
            'k_den1_sat': {'color': '#4CAF50', 'marker': 's'},
            'k_den2_uns': {'color': '#2196F3', 'marker': 'o'},
            'k_den2_sat': {'color': '#2196F3', 'marker': 's'},
            'k_anammox_uns': {'color': '#9C27B0', 'marker': 'o'},
            'k_anammox_sat': {'color': '#9C27B0', 'marker': 's'},
        }

        for j, pname in enumerate(param_names):
            style = param_styles.get(pname, {'color': 'gray', 'marker': 'x'})
            ax.scatter(mu_star[j], sigma[j], s=120, c=style['color'],
                      marker=style['marker'], edgecolors='black', linewidth=0.5, zorder=5)

        max_val = max(np.max(mu_star), np.max(sigma)) * 1.15
        x_ref = np.linspace(0, max_val, 50)
        ax.plot(x_ref, x_ref, 'k--', alpha=0.3, linewidth=1, label='σ = μ*')
        ax.plot(x_ref, x_ref * 0.5, 'k:', alpha=0.2, linewidth=1, label='σ = 0.5μ*')

        ax.set_xlabel('μ* (mean absolute elementary effect)', fontsize=10)
        ax.set_ylabel('σ (standard deviation of EE)', fontsize=10)
        ax.set_title(output_titles.get(ok, ok), fontsize=11, fontweight='bold')
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)

        from matplotlib.lines import Line2D
        legend_items = []
        process_labels = [
            ('Nitrification 1', '#D32F2F'),
            ('Nitrification 2', '#FF9800'),
            ('Denitrification 1', '#4CAF50'),
            ('Denitrification 2', '#2196F3'),
            ('Anammox', '#9C27B0'),
        ]
        for proc_label, proc_color in process_labels:
            legend_items.append(Line2D([0], [0], marker='o', color='w',
                               markerfacecolor=proc_color, markersize=7,
                               markeredgecolor='black', markeredgewidth=0.3,
                               label=f'{proc_label} (●USZ □SZ)'))
        legend_items.append(Line2D([0], [0], color='k', linestyle='--', alpha=0.3, label='σ = μ*'))
        ax.legend(handles=legend_items, fontsize=6.5, loc='upper left',
                  framealpha=0.9, edgecolor='gray')

    for idx in range(n_plots, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.suptitle('MORRIS ELEMENTARY EFFECTS — GLOBAL SCREENING\n'
                 '(High μ*: influential parameter; High σ: non-linear / interactions)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'morris_mu_sigma.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: morris_mu_sigma.png")

    fig2, axes2 = plt.subplots(2, 3, figsize=(20, 12))
    axes2_flat = axes2.flatten()
    output_keys_ordered = ['USZ_NH4_N', 'USZ_NO2_N', 'USZ_NO3_N',
                           'SZ_NH4_N', 'SZ_NO2_N', 'SZ_NO3_N']

    for idx, ok in enumerate(output_keys_ordered):
        ax = axes2_flat[idx]
        if ok not in morris_results:
            ax.set_visible(False)
            continue
        si = morris_results[ok]
        mu_star = si['mu_star']
        sort_idx = np.argsort(mu_star)

        sorted_names = [param_names[j] for j in sort_idx]
        sorted_vals = mu_star[sort_idx]

        colors = ['#1976D2' if 'uns' in n or 'init' in n else '#D32F2F' for n in sorted_names]
        y_pos = np.arange(len(sorted_names))
        ax.barh(y_pos, sorted_vals, color=colors, edgecolor='white', height=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_names, fontsize=8)
        ax.set_xlabel('μ* (mean absolute elementary effect)', fontsize=9)
        ax.set_title(output_titles.get(ok, ok), fontsize=11, fontweight='bold')

    plt.suptitle('MORRIS μ* RANKING — PARAMETER IMPORTANCE\n'
                 '(Blue = USZ parameters, Red = SZ parameters)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'morris_ranking.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: morris_ranking.png")

def run_sobol_sensitivity(model, output_dir, n_samples=128):
    from SALib.sample import saltelli
    from SALib.analyze import sobol as sobol_analyze

    os.makedirs(output_dir, exist_ok=True)

    param_names, bounds = model.get_sensitivity_bounds()
    n_params = len(param_names)

    problem = {
        'num_vars': n_params,
        'names': param_names,
        'bounds': bounds
    }

    total_evals = n_samples * (2 * n_params + 2)
    print(f"\n--- Sobol Sensitivity Analysis (N={n_samples}) ---")
    print(f"Parameters: {n_params}")
    print(f"Total model evaluations: {total_evals}")

    X = saltelli.sample(problem, N=n_samples, calc_second_order=False)
    print(f"Sample matrix shape: {X.shape}")

    output_keys = ['USZ_NH4_N', 'USZ_NO2_N', 'USZ_NO3_N',
                    'SZ_NH4_N', 'SZ_NO2_N', 'SZ_NO3_N']
    Y_dict = _sa_model_evaluator(model, X, output_keys)

    sobol_results = {}
    for ok in output_keys:
        Y = Y_dict[ok]
        valid = np.isfinite(Y)
        frac_valid = valid.sum() / len(Y)

        if frac_valid < 0.5:
            print(f"  WARNING: Only {frac_valid*100:.0f}% valid for {ok}, skipping.")
            continue

        Y_clean = Y.copy()
        Y_clean[~valid] = np.nanmedian(Y)

        try:
            si = sobol_analyze.analyze(problem, Y_clean,
                                        calc_second_order=False,
                                        print_to_console=False)
            sobol_results[ok] = si
            print(f"  {ok}: S1 sum = {np.sum(si['S1']):.3f}, "
                  f"ST sum = {np.sum(si['ST']):.3f}")
        except Exception as e:
            print(f"  WARNING: Sobol analysis failed for {ok}: {e}")

    if not sobol_results:
        print("ERROR: All Sobol analyses failed")
        return None

    for ok, si in sobol_results.items():
        df = pd.DataFrame({
            'Parameter': param_names,
            'S1': si['S1'],
            'S1_conf': si['S1_conf'],
            'ST': si['ST'],
            'ST_conf': si['ST_conf'],
            'Interaction': np.clip(si['ST'] - si['S1'], 0, None)
        })
        fname = f'sobol_{ok}.csv'
        df.to_csv(os.path.join(output_dir, fname), index=False)

    print("Saved: sobol_*.csv files")

    plot_sobol_bar_charts(param_names, sobol_results, output_dir)
    plot_sobol_heatmap(param_names, sobol_results, output_dir)
    plot_sobol_radial(param_names, sobol_results, output_dir)

    return sobol_results

def plot_sobol_bar_charts(param_names, sobol_results, output_dir):
    output_titles = {
        'USZ_NH4_N': 'USZ NH₄-N', 'USZ_NO2_N': 'USZ NO₂-N', 'USZ_NO3_N': 'USZ NO₃-N',
        'SZ_NH4_N': 'SZ NH₄-N', 'SZ_NO2_N': 'SZ NO₂-N', 'SZ_NO3_N': 'SZ NO₃-N'
    }

    fig, axes = plt.subplots(2, 3, figsize=(22, 14))
    axes_flat = axes.flatten()
    output_keys_ordered = ['USZ_NH4_N', 'USZ_NO2_N', 'USZ_NO3_N',
                           'SZ_NH4_N', 'SZ_NO2_N', 'SZ_NO3_N']

    for idx, ok in enumerate(output_keys_ordered):
        ax = axes_flat[idx]
        if ok not in sobol_results:
            ax.set_visible(False)
            continue

        si = sobol_results[ok]
        S1 = np.clip(si['S1'], 0, 1)
        ST = np.clip(si['ST'], 0, 1)
        S1_conf = si['S1_conf']
        ST_conf = si['ST_conf']

        sort_idx = np.argsort(ST)
        sorted_names = [param_names[j] for j in sort_idx]
        S1_sorted = S1[sort_idx]
        ST_sorted = ST[sort_idx]
        S1_conf_sorted = S1_conf[sort_idx]
        ST_conf_sorted = ST_conf[sort_idx]

        y_pos = np.arange(len(sorted_names))
        bar_height = 0.35

        ax.barh(y_pos + bar_height/2, ST_sorted, bar_height,
                xerr=ST_conf_sorted, capsize=2,
                color='#FF7043', edgecolor='white', label='ST (Total)')
        ax.barh(y_pos - bar_height/2, S1_sorted, bar_height,
                xerr=S1_conf_sorted, capsize=2,
                color='#42A5F5', edgecolor='white', label='S1 (First-order)')

        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_names, fontsize=8)
        ax.set_xlabel('Sobol Index', fontsize=9)
        ax.set_title(output_titles.get(ok, ok), fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='lower right')
        ax.set_xlim(left=0)

    plt.suptitle('SOBOL SENSITIVITY INDICES — FIRST-ORDER (S1) AND TOTAL (ST)\n'
                 '(S1 = main effect; ST = main + interactions; ST−S1 = interaction contribution)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'sobol_bar_charts.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: sobol_bar_charts.png")

def plot_sobol_heatmap(param_names, sobol_results, output_dir):
    output_titles = {
        'USZ_NH4_N': 'USZ NH₄-N', 'USZ_NO2_N': 'USZ NO₂-N', 'USZ_NO3_N': 'USZ NO₃-N',
        'SZ_NH4_N': 'SZ NH₄-N', 'SZ_NO2_N': 'SZ NO₂-N', 'SZ_NO3_N': 'SZ NO₃-N'
    }
    output_keys_ordered = ['USZ_NH4_N', 'USZ_NO2_N', 'USZ_NO3_N',
                           'SZ_NH4_N', 'SZ_NO2_N', 'SZ_NO3_N']

    present_keys = [k for k in output_keys_ordered if k in sobol_results]
    if not present_keys:
        return

    n_params = len(param_names)
    n_outputs = len(present_keys)

    ST_matrix = np.zeros((n_params, n_outputs))
    for j, ok in enumerate(present_keys):
        ST_matrix[:, j] = np.clip(sobol_results[ok]['ST'], 0, 1)

    max_ST = np.max(ST_matrix, axis=1)
    sort_idx = np.argsort(max_ST)[::-1]

    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(ST_matrix[sort_idx], cmap='YlOrRd', aspect='auto',
                    vmin=0, vmax=max(np.max(ST_matrix), 0.5))

    ax.set_xticks(np.arange(n_outputs))
    ax.set_xticklabels([output_titles.get(k, k) for k in present_keys],
                        fontsize=10, rotation=45, ha='right')
    ax.set_yticks(np.arange(n_params))
    ax.set_yticklabels([param_names[i] for i in sort_idx], fontsize=9)

    for i in range(n_params):
        for j in range(n_outputs):
            val = ST_matrix[sort_idx[i], j]
            color = 'white' if val > 0.3 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                   fontsize=8, color=color, fontweight='bold' if val > 0.15 else 'normal')

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Total-Order Sobol Index (ST)', fontsize=10)

    ax.set_title('SOBOL TOTAL-ORDER SENSITIVITY HEATMAP\n'
                 '(Parameters × Model Outputs)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'sobol_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: sobol_heatmap.png")

def plot_sobol_radial(param_names, sobol_results, output_dir):
    output_titles = {
        'USZ_NH4_N': 'USZ NH₄-N', 'USZ_NO2_N': 'USZ NO₂-N', 'USZ_NO3_N': 'USZ NO₃-N',
        'SZ_NH4_N': 'SZ NH₄-N', 'SZ_NO2_N': 'SZ NO₂-N', 'SZ_NO3_N': 'SZ NO₃-N'
    }

    present_keys = [k for k in sobol_results.keys()]
    if not present_keys:
        return

    max_ST = np.zeros(len(param_names))
    for ok in present_keys:
        max_ST = np.maximum(max_ST, np.clip(sobol_results[ok]['ST'], 0, 1))
    top_idx = np.argsort(max_ST)[-min(8, len(param_names)):][::-1]
    top_names = [param_names[i] for i in top_idx]

    n_vars = len(top_names)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    fig = plt.figure(figsize=(22, 9))
    ax_left = fig.add_subplot(1, 2, 1, polar=True)
    ax_right = fig.add_subplot(1, 2, 2, polar=True)
    axes = [ax_left, ax_right]

    legend_handles = []
    legend_labels = []

    for ax_idx, metric in enumerate(['S1', 'ST']):
        ax = axes[ax_idx]
        colors = plt.cm.tab10(np.linspace(0, 1, len(present_keys)))

        for c_idx, ok in enumerate(present_keys):
            si = sobol_results[ok]
            vals = [max(0, si[metric][i]) for i in top_idx]
            vals += vals[:1]
            line, = ax.plot(angles, vals, 'o-', linewidth=2, markersize=5,
                           color=colors[c_idx])
            ax.fill(angles, vals, alpha=0.05, color=colors[c_idx])

            if ax_idx == 0:
                legend_handles.append(line)
                legend_labels.append(output_titles.get(ok, ok))

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(top_names, fontsize=10, fontweight='bold')
        ax.tick_params(axis='x', pad=18)
        ax.set_title(f'{"First-Order (S1)" if metric == "S1" else "Total-Order (ST)"}',
                     fontsize=13, fontweight='bold', pad=30)
        ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))

    fig.legend(legend_handles, legend_labels,
               loc='center right', fontsize=10, frameon=True,
               fancybox=True, shadow=False, framealpha=0.9,
               edgecolor='gray', borderpad=1.0,
               bbox_to_anchor=(0.99, 0.5))

    plt.suptitle('SOBOL SENSITIVITY — RADIAL COMPARISON (Top Parameters)',
                 fontsize=15, fontweight='bold', y=0.98)
    plt.subplots_adjust(left=0.05, right=0.84, top=0.88, bottom=0.05, wspace=0.35)
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'sobol_radial.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: sobol_radial.png")

def plot_kinetic_correlation_heatmap(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    combined_chain = model.get_combined_chain()
    if combined_chain is None or len(combined_chain) == 0:
        print("WARNING: No combined chain for kinetic correlation heatmap.")
        return None

    kinetic_chain = combined_chain[:, :10]
    kinetic_names = [
        'k_nit1_uns', 'k_nit1_sat',
        'k_nit2_uns', 'k_nit2_sat',
        'k_den1_uns', 'k_den1_sat',
        'k_den2_uns', 'k_den2_sat',
        'k_anammox_uns', 'k_anammox_sat'
    ]

    display_names = [
        'k_nit1\nUSZ', 'k_nit1\nSZ',
        'k_nit2\nUSZ', 'k_nit2\nSZ',
        'k_den1\nUSZ', 'k_den1\nSZ',
        'k_den2\nUSZ', 'k_den2\nSZ',
        'k_anammox\nUSZ', 'k_anammox\nSZ'
    ]

    valid_mask = np.all(kinetic_chain > 0, axis=1)
    kinetic_filtered = kinetic_chain[valid_mask]

    if len(kinetic_filtered) < 20:
        print(f"WARNING: Only {len(kinetic_filtered)} valid samples for correlation. Skipping.")
        return None

    corr_matrix = np.corrcoef(kinetic_filtered.T)
    n = len(kinetic_names)

    fig, ax = plt.subplots(figsize=(14, 12))

    cmap = plt.cm.RdBu_r

    im = ax.imshow(corr_matrix, cmap=cmap, vmin=-1, vmax=1, aspect='equal')

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(display_names, fontsize=10, fontweight='bold')
    ax.set_yticklabels(display_names, fontsize=10, fontweight='bold')
    ax.tick_params(axis='x', rotation=0)

    for i, name in enumerate(kinetic_names):
        color = '#2E7D32' if 'uns' in name else '#1565C0'
        ax.get_xticklabels()[i].set_color(color)
        ax.get_yticklabels()[i].set_color(color)

    for i in range(n):
        for j in range(n):
            val = corr_matrix[i, j]
            text_color = 'white' if abs(val) > 0.55 else 'black'
            fontweight = 'bold' if abs(val) > 0.3 else 'normal'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                   fontsize=9, color=text_color, fontweight=fontweight)

    for i in range(n + 1):
        ax.axhline(i - 0.5, color='gray', linewidth=0.5, alpha=0.5)
        ax.axvline(i - 0.5, color='gray', linewidth=0.5, alpha=0.5)

    group_boundaries = [1.5, 3.5, 5.5, 7.5]  # After nit1, nit2, den1, den2
    for b in group_boundaries:
        ax.axhline(b, color='black', linewidth=2.0, alpha=0.8)
        ax.axvline(b, color='black', linewidth=2.0, alpha=0.8)

    group_labels = ['Nitrification\nStep 1', 'Nitrification\nStep 2',
                    'Denitrification\nStep 1', 'Denitrification\nStep 2', 'Anammox']
    group_centers = [0.5, 2.5, 4.5, 6.5, 8.5]
    for lbl, cx in zip(group_labels, group_centers):
        ax.text(cx, -1.2, lbl, ha='center', va='center', fontsize=9,
               fontweight='bold', fontstyle='italic', color='#424242')

    cbar = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.03)
    cbar.set_label('Pearson Correlation Coefficient', fontsize=11, fontweight='bold')
    cbar.ax.tick_params(labelsize=9)

    ax.set_title('KINETIC PARAMETER CORRELATION MATRIX\n'
                 '(10 rate constants from MCMC posterior — within-zone rigorous, cross-zone approximate)\n',
                 fontsize=13, fontweight='bold', pad=35)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2E7D32', edgecolor='black', label='USZ parameters'),
                       Patch(facecolor='#1565C0', edgecolor='black', label='SZ parameters')]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10,
              frameon=True, fancybox=True, framealpha=0.9)

    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'kinetic_correlation_heatmap.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: kinetic_correlation_heatmap.png")

    process_order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # already in order
    zone_order = [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]  # USZ: 0,2,4,6,8  SZ: 1,3,5,7,9
    zone_display = [
        'k_nit1_USZ', 'k_nit2_USZ', 'k_den1_USZ', 'k_den2_USZ', 'k_anammox_USZ',
        'k_nit1_SZ', 'k_nit2_SZ', 'k_den1_SZ', 'k_den2_SZ', 'k_anammox_SZ'
    ]

    corr_reordered = corr_matrix[np.ix_(zone_order, zone_order)]

    fig2, ax2 = plt.subplots(figsize=(13, 11))
    im2 = ax2.imshow(corr_reordered, cmap=cmap, vmin=-1, vmax=1, aspect='equal')

    ax2.set_xticks(np.arange(n))
    ax2.set_yticks(np.arange(n))
    ax2.set_xticklabels(zone_display, fontsize=10, fontweight='bold', rotation=45, ha='right')
    ax2.set_yticklabels(zone_display, fontsize=10, fontweight='bold')

    for i in range(n):
        color = '#2E7D32' if i < 5 else '#1565C0'
        ax2.get_xticklabels()[i].set_color(color)
        ax2.get_yticklabels()[i].set_color(color)

    for i in range(n):
        for j in range(n):
            val = corr_reordered[i, j]
            text_color = 'white' if abs(val) > 0.55 else 'black'
            fontweight = 'bold' if abs(val) > 0.3 else 'normal'
            ax2.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=9, color=text_color, fontweight=fontweight)

    for i in range(n + 1):
        ax2.axhline(i - 0.5, color='gray', linewidth=0.5, alpha=0.5)
        ax2.axvline(i - 0.5, color='gray', linewidth=0.5, alpha=0.5)

    ax2.axhline(4.5, color='black', linewidth=3.0, alpha=0.9)
    ax2.axvline(4.5, color='black', linewidth=3.0, alpha=0.9)

    ax2.text(2.0, -1.0, 'UNSATURATED ZONE', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#2E7D32')
    ax2.text(7.0, -1.0, 'SATURATED ZONE', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#1565C0')

    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.82, pad=0.03)
    cbar2.set_label('Pearson Correlation Coefficient', fontsize=11, fontweight='bold')
    cbar2.ax.tick_params(labelsize=9)

    ax2.set_title('KINETIC PARAMETER CORRELATION — GROUPED BY ZONE\n'
                  '(USZ block vs SZ block — cross-zone correlations approximate*)\n'
                  '*Two-stage sequential MCMC; within-zone correlations are rigorous',
                  fontsize=13, fontweight='bold', pad=30)

    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'kinetic_correlation_by_zone.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: kinetic_correlation_by_zone.png")

    corr_df = pd.DataFrame(corr_matrix, index=kinetic_names, columns=kinetic_names)
    corr_df.to_csv(os.path.join(output_dir, 'kinetic_correlation_matrix.csv'))
    print("Saved: kinetic_correlation_matrix.csv")

    return corr_matrix

def save_sensitivity_report(oat_result, morris_result, sobol_result,
                            param_names, output_dir):
    filepath = os.path.join(output_dir, 'sensitivity_report.txt')

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("SENSITIVITY ANALYSIS REPORT\n")
        f.write("Anammox Bioretention Model — Hybrid Two-Stage Calibration\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total parameters analysed: {len(param_names)}\n")
        f.write(f"Parameters: {', '.join(param_names)}\n\n")

        output_keys = ['USZ_NH4_N', 'USZ_NO2_N', 'USZ_NO3_N',
                        'SZ_NH4_N', 'SZ_NO2_N', 'SZ_NO3_N']

        f.write("-" * 80 + "\n")
        f.write("1. ONE-AT-A-TIME (OAT) LOCAL SENSITIVITY\n")
        f.write("-" * 80 + "\n")
        if oat_result is not None:
            for ok in output_keys:
                sens = oat_result['sensitivity'].get(ok)
                if sens is not None:
                    f.write(f"\n  {ok}:\n")
                    sort_idx = np.argsort(np.abs(sens))[::-1]
                    for rank, j in enumerate(sort_idx[:5]):
                        f.write(f"    #{rank+1}: {param_names[j]:20s}  S = {sens[j]:+.4f}\n")
        else:
            f.write("  (Not computed)\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("2. MORRIS ELEMENTARY EFFECTS (GLOBAL SCREENING)\n")
        f.write("-" * 80 + "\n")
        if morris_result is not None:
            for ok in output_keys:
                si = morris_result.get(ok)
                if si is not None:
                    f.write(f"\n  {ok} (top 5 by μ*):\n")
                    sort_idx = np.argsort(si['mu_star'])[::-1]
                    for rank, j in enumerate(sort_idx[:5]):
                        f.write(f"    #{rank+1}: {param_names[j]:20s}  "
                                f"μ* = {si['mu_star'][j]:.4f},  "
                                f"σ = {si['sigma'][j]:.4f}\n")
        else:
            f.write("  (Not computed)\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("3. SOBOL VARIANCE-BASED SENSITIVITY (GLOBAL)\n")
        f.write("-" * 80 + "\n")
        if sobol_result is not None:
            for ok in output_keys:
                si = sobol_result.get(ok)
                if si is not None:
                    f.write(f"\n  {ok} (top 5 by ST):\n")
                    ST = np.clip(si['ST'], 0, 1)
                    sort_idx = np.argsort(ST)[::-1]
                    for rank, j in enumerate(sort_idx[:5]):
                        S1_val = max(0, si['S1'][j])
                        interaction = max(0, ST[j] - S1_val)
                        f.write(f"    #{rank+1}: {param_names[j]:20s}  "
                                f"S1 = {S1_val:.4f},  ST = {ST[j]:.4f},  "
                                f"Interaction = {interaction:.4f}\n")
        else:
            f.write("  (Not computed)\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("CROSS-METHOD PARAMETER IMPORTANCE RANKING\n")
        f.write("=" * 80 + "\n")
        f.write("(Top 5 most influential parameters per output across all methods)\n\n")

        for ok in output_keys:
            f.write(f"\n  {ok}:\n")
            rankings = {}

            if oat_result and ok in oat_result['sensitivity']:
                oat_order = np.argsort(np.abs(oat_result['sensitivity'][ok]))[::-1]
                for rank, j in enumerate(oat_order[:5]):
                    rankings.setdefault(param_names[j], []).append(('OAT', rank + 1))

            if morris_result and ok in morris_result:
                morris_order = np.argsort(morris_result[ok]['mu_star'])[::-1]
                for rank, j in enumerate(morris_order[:5]):
                    rankings.setdefault(param_names[j], []).append(('Morris', rank + 1))

            if sobol_result and ok in sobol_result:
                sobol_order = np.argsort(np.clip(sobol_result[ok]['ST'], 0, 1))[::-1]
                for rank, j in enumerate(sobol_order[:5]):
                    rankings.setdefault(param_names[j], []).append(('Sobol', rank + 1))

            scored = []
            for pname, ranks in rankings.items():
                avg_rank = np.mean([r for _, r in ranks])
                n_methods = len(ranks)
                scored.append((pname, avg_rank, n_methods, ranks))
            scored.sort(key=lambda x: (x[1], -x[2]))

            for pname, avg_rank, n_meth, ranks in scored[:5]:
                rank_str = ', '.join(f'{m}=#{r}' for m, r in ranks)
                f.write(f"    {pname:20s}  avg rank={avg_rank:.1f}  "
                        f"({n_meth} methods: {rank_str})\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF SENSITIVITY REPORT\n")
        f.write("=" * 80 + "\n")

    print(f"Saved: sensitivity_report.txt")

def run_full_sensitivity_analysis(model, output_dir, oat=True, morris=True,
                                   sobol=True, morris_trajectories=20,
                                   sobol_n=128):
    sa_dir = os.path.join(output_dir, 'Sensitivity_Analysis')
    os.makedirs(sa_dir, exist_ok=True)

    param_names = list(model.ALL_PARAM_NAMES)

    print("\n" + "=" * 80)
    print("SENSITIVITY ANALYSIS SUITE")
    print("=" * 80)
    print(f"Parameters: {len(param_names)}")
    print(f"Methods: OAT={oat}, Morris={morris}, Sobol={sobol}")
    print(f"Output directory: {sa_dir}")
    print("=" * 80)

    oat_result = None
    morris_result = None
    sobol_result = None

    if oat:
        oat_result = run_oat_sensitivity(model, sa_dir)

    if morris:
        morris_result = run_morris_sensitivity(model, sa_dir,
                                                n_trajectories=morris_trajectories)

    if sobol:
        sobol_result = run_sobol_sensitivity(model, sa_dir, n_samples=sobol_n)

    print("\n--- Kinetic Parameter Correlation Heatmap ---")
    plot_kinetic_correlation_heatmap(model, sa_dir)

    save_sensitivity_report(oat_result, morris_result, sobol_result,
                            param_names, sa_dir)

    print("\n" + "=" * 80)
    print("SENSITIVITY ANALYSIS COMPLETE")
    print(f"All outputs saved to: {sa_dir}")
    print("=" * 80)

    return {
        'oat': oat_result,
        'morris': morris_result,
        'sobol': sobol_result
    }

def sanitize_filename(name):
    invalid_chars = '<>:"/\\|?*'
    sanitized = name
    for char in invalid_chars:
        sanitized = sanitized.replace(char, '_')
    sanitized = sanitized.strip('. ')
    while '__' in sanitized:
        sanitized = sanitized.replace('__', '_')
    return sanitized

def get_prediction_scenario():
    print("\n" + "="*80)
    print("PREDICTION MODE - INPUT NEW TEST SCENARIO")
    print("="*80)
    print("\nEnter inflow concentrations for the prediction scenario:")
    print("(Press Enter to use default values based on Anammox experiment)")

    scenario = {}
    scenario['NH4_N'] = float(_safe_input("  NH4_N (mg/L) [default: 33.0]: ", "33.0"))
    scenario['NO2_N'] = float(_safe_input("  NO2_N (mg/L) [default: 0.00315]: ", "0.00315"))
    scenario['NO3_N'] = float(_safe_input("  NO3_N (mg/L) [default: 0.36]: ", "0.36"))
    scenario['Org_N'] = float(_safe_input("  Org_N (mg/L) [default: 0.0]: ", "0.0"))
    scenario['COD'] = float(_safe_input("  COD (mg/L) [default: 65.0]: ", "65.0"))
    scenario['O2'] = float(_safe_input("  O2 (mg/L) [default: 8.0]: ", "8.0"))
    scenario['dry_duration'] = float(_safe_input("  Dry duration (hours) [default: 48.0]: ", "48.0"))
    scenario['name'] = _safe_input("  Scenario name [optional]: ",
                                   f"Prediction_NH4_{scenario['NH4_N']:.1f}")

    print("\n" + "-"*80)
    print("PREDICTION SCENARIO SUMMARY:")
    print("-"*80)
    for key, value in scenario.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print("-"*80)
    return scenario

def run_prediction_simulation(model, prediction_inflow, flow_data, dry_duration,
                              config, n_samples=1000, max_spinup_cycles=10,
                              convergence_tol=0.05):
    if model.stage1_result is None or model.stage2_result is None:
        print("ERROR: Both calibration stages must be completed")
        return None

    sz_chain = model.stage1_result['chain_physical']
    usz_chain = model.stage2_result['chain_physical']
    n_sz = len(sz_chain)
    n_usz = len(usz_chain)
    n_total = min(n_sz, n_usz)

    if n_total < n_samples:
        sample_idx = np.arange(n_total)
    else:
        sample_idx = np.random.choice(n_total, n_samples, replace=False)

    emc_predictions = {'unsaturated': {'NH4_N': [], 'NO2_N': [], 'NO3_N': []},
                       'saturated': {'NH4_N': [], 'NO2_N': [], 'NO3_N': []}}
    spinup_cycles_used = []
    n_successful = 0

    wet_phases = model.calibration_data.get('wet_phases', [])
    if not wet_phases:
        print("ERROR: No wet phases available for prediction")
        return None

    N_tanks = model.calibration_data['N_tanks']

    print(f"\nRunning prediction with {len(sample_idx)} parameter samples...")
    print(f"Physics: SZ from batch (fixed), USZ from spin-up (same as calibration)")
    print(f"Dry duration: {dry_duration}h, Max spin-up cycles: {max_spinup_cycles}")
    print(f"\nPrediction inflow concentrations:")
    for key in ['NH4_N', 'NO2_N', 'NO3_N', 'COD', 'O2']:
        print(f"  {key}: {prediction_inflow.get(key, 'N/A')} mg/L")

    best_usz = model.stage2_result['best_params']
    best_sz = model.stage1_result['best_params']

    obs_ic = model._get_best_sz_batch_ic(dry_duration, prediction_inflow)
    ic_source = obs_ic.get('source', 'unknown')

    pred_cod = prediction_inflow.get('COD', 0.0)
    cal_inflow_cod = config.get('inflow', {}).get('COD', 50.0)
    if pred_cod > 0 and cal_inflow_cod > 0:
        cod_after_usz = model.default_cod_values['unsaturated'] * (pred_cod / cal_inflow_cod)
    else:
        cod_after_usz = 0.0

    sz_batch_ic_pred = {
        'NH4_N': obs_ic['NH4_N'],
        'NO2_N': obs_ic['NO2_N'],
        'NO3_N': obs_ic['NO3_N'],
        'COD': cod_after_usz if cod_after_usz > 0 else obs_ic.get('COD', 10.0),
        'O2': obs_ic.get('O2', config.get('do_after_unsaturated', 4.5))
    }
    print(f"\n  SZ batch IC source: {ic_source}")
    print(f"  SZ batch IC: NH4={sz_batch_ic_pred['NH4_N']:.2f}, "
          f"NO2={sz_batch_ic_pred['NO2_N']:.3f}, NO3={sz_batch_ic_pred['NO3_N']:.2f}, "
          f"COD={sz_batch_ic_pred['COD']:.1f}, O2={sz_batch_ic_pred['O2']:.1f}")

    for idx in tqdm(sample_idx, desc="Prediction"):
        sz = sz_chain[idx % n_sz]    # 5 SZ kinetic params
        usz = usz_chain[idx % n_usz]  # 5 USZ kinetic params

        k_arr_usz = model._build_k_arr_usz(usz[0], usz[1], usz[2], usz[3], usz[4])
        k_arr_sz = model._build_k_arr_sz(*sz)

        batch_result = model.simulate_sz_batch(sz, sz_batch_ic_pred, dry_duration)
        if batch_result is None:
            continue
        sz_end_of_dry = batch_result['final_state_sz']

        saved_sz_eod = model._sz_end_of_dry
        saved_dry_dur = model.dry_duration
        model._sz_end_of_dry = sz_end_of_dry
        model.dry_duration = dry_duration  # Use prediction dry duration, not calibration

        spinup = model._spinup_usz_ics(
            k_arr_usz, k_arr_sz, flow_data, prediction_inflow,
            wet_phases[0], N_tanks, max_cycles=max_spinup_cycles
        )
        model._sz_end_of_dry = saved_sz_eod  # Restore
        model.dry_duration = saved_dry_dur   # Restore

        if spinup is None:
            continue

        spinup_cycles_used.append(spinup['n_cycles'])

        final_ic = {
            'unsaturated': spinup['usz_ics'],
            'saturated': sz_end_of_dry  # FIXED from batch, not drifted
        }
        final_wet_result = model.simulate_wet_phase(
            k_arr_usz, k_arr_sz, flow_data, prediction_inflow,
            final_ic, wet_phases[0], N_tanks
        )
        if final_wet_result is None:
            continue

        emc = calculate_emc_both_zones(final_wet_result['results'])
        if emc is None:
            continue

        for zone in ['unsaturated', 'saturated']:
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                val = emc[zone].get(sp)
                if val is not None and np.isfinite(val):
                    emc_predictions[zone][sp].append(val)

        n_successful += 1

    avg_cycles = np.mean(spinup_cycles_used) if spinup_cycles_used else 0
    print(f"\nAverage spin-up cycles used: {avg_cycles:.1f}")
    print(f"Successful predictions: {n_successful}/{len(sample_idx)}")

    return {
        'emc_predictions': emc_predictions,
        'n_successful': n_successful,
        'n_attempted': len(sample_idx),
        'avg_spinup_cycles': avg_cycles
    }

def generate_prediction_summary(prediction_result, prediction_inflow, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    emc = prediction_result['emc_predictions']
    summary_rows = []

    for zone in ['unsaturated', 'saturated']:
        for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
            values = emc[zone][sp]
            if values:
                summary_rows.append({
                    'Zone': zone.upper(),
                    'Species': sp,
                    'Inflow': prediction_inflow.get(sp, 'N/A'),
                    'Predicted_Median': np.median(values),
                    'Predicted_Mean': np.mean(values),
                    'CI_2.5%': np.percentile(values, 2.5),
                    'CI_97.5%': np.percentile(values, 97.5),
                    'Std': np.std(values),
                    'N_samples': len(values)
                })

    summary_df = pd.DataFrame(summary_rows)
    csv_path = os.path.join(output_dir, 'prediction_summary.csv')
    summary_df.to_csv(csv_path, index=False)
    print(f"Saved: prediction_summary.csv")
    return summary_df

def plot_prediction_results(prediction_result, prediction_inflow, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    emc = prediction_result['emc_predictions']

    species = ['NH4_N', 'NO2_N', 'NO3_N']
    species_titles = {'NH4_N': 'NH4-N', 'NO2_N': 'NO2-N', 'NO3_N': 'NO3-N'}
    zone_colors = {'unsaturated': '#2E7D32', 'saturated': '#1976D2'}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for col, sp in enumerate(species):
        ax = axes[col]
        inflow_val = prediction_inflow.get(sp, 0)
        x_labels = ['Inflow', 'USZ Outflow', 'SZ Outflow']
        x_pos = [0, 1, 2]

        ax.bar(x_pos[0], inflow_val, color='gray', alpha=0.7, label='Inflow')

        usz_vals = emc['unsaturated'][sp]
        if usz_vals:
            usz_med = np.median(usz_vals)
            usz_ci_low = np.percentile(usz_vals, 2.5)
            usz_ci_high = np.percentile(usz_vals, 97.5)
            ax.bar(x_pos[1], usz_med, yerr=[[usz_med - usz_ci_low], [usz_ci_high - usz_med]],
                   capsize=10, color=zone_colors['unsaturated'], alpha=0.7)

        sz_vals = emc['saturated'][sp]
        if sz_vals:
            sz_med = np.median(sz_vals)
            sz_ci_low = np.percentile(sz_vals, 2.5)
            sz_ci_high = np.percentile(sz_vals, 97.5)
            ax.bar(x_pos[2], sz_med, yerr=[[sz_med - sz_ci_low], [sz_ci_high - sz_med]],
                   capsize=10, color=zone_colors['saturated'], alpha=0.7)

            if inflow_val > 0:
                removal = 100 * (inflow_val - sz_med) / inflow_val

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_ylabel('Concentration (mg/L)')
        ax.set_title(species_titles[sp], fontsize=12, fontweight='bold')
        if sp == 'NH4_N':
            ax.set_ylim(0, NH4_YLIM_USZ)

    plt.suptitle('PREDICTION: Inflow vs Predicted Outflow Concentrations\n(Error bars show 95% CI)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'prediction_concentrations.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: prediction_concentrations.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    zones = ['unsaturated', 'saturated']

    for row, zone in enumerate(zones):
        for col, sp in enumerate(species):
            ax = axes[row, col]
            values = emc[zone][sp]
            if values:
                ax.hist(values, bins=30, color=zone_colors[zone], edgecolor='white', alpha=0.7)
                med = np.median(values)
                ci_low = np.percentile(values, 2.5)
                ci_high = np.percentile(values, 97.5)
                ax.axvline(med, color='red', linestyle='-', linewidth=2, label=f'Median: {med:.3f}')
                ax.axvline(ci_low, color='orange', linestyle='--', linewidth=1.5)
                ax.axvline(ci_high, color='orange', linestyle='--', linewidth=1.5)

                inflow_val = prediction_inflow.get(sp, 0)
                if inflow_val > 0:
                    ax.axvline(inflow_val, color='gray', linestyle=':', linewidth=2,
                             label=f'Inflow: {inflow_val:.3f}')
                ax.legend(fontsize=8)

            ax.set_xlabel('Concentration (mg/L)')
            ax.set_ylabel('Frequency')
            ax.set_title(f'{zone.upper()}: {species_titles[sp]}')

    plt.suptitle('PREDICTION: Distribution of Predicted EMC\n(from MCMC posterior samples)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'prediction_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: prediction_distributions.png")

def save_prediction_report(prediction_scenario, prediction_result, prediction_inflow,
                          calibration_config, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'prediction_report.txt')
    emc = prediction_result['emc_predictions']

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("ANAMMOX BIORETENTION MODEL - PREDICTION REPORT\n")
        f.write("(Hybrid Two-Stage Calibration)\n")
        f.write("="*80 + "\n\n")

        f.write(f"Scenario Name: {prediction_scenario['name']}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Successful predictions: {prediction_result['n_successful']}/{prediction_result['n_attempted']}\n")
        f.write(f"Average spin-up cycles: {prediction_result['avg_spinup_cycles']:.1f}\n\n")

        f.write("-"*80 + "\n")
        f.write("INFLOW CONCENTRATIONS:\n")
        f.write("-"*80 + "\n")
        for key, value in prediction_inflow.items():
            f.write(f"  {key}: {value:.4f} mg/L\n")

        f.write("\n" + "-"*80 + "\n")
        f.write("OPERATIONAL PARAMETERS:\n")
        f.write("-"*80 + "\n")
        f.write(f"  Dry Duration: {prediction_scenario['dry_duration']} hours\n")
        f.write(f"  Calibration Dataset: {calibration_config['name']}\n")

        f.write("\n" + "-"*80 + "\n")
        f.write("PREDICTED OUTFLOW CONCENTRATIONS (with 95% CI):\n")
        f.write("-"*80 + "\n")

        for zone in ['unsaturated', 'saturated']:
            f.write(f"\n{zone.upper()} ZONE:\n")
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                values = emc[zone][sp]
                if values:
                    med = np.median(values)
                    ci_low = np.percentile(values, 2.5)
                    ci_high = np.percentile(values, 97.5)
                    inflow = prediction_inflow.get(sp, 0)

                    if inflow > 0:
                        removal = 100 * (inflow - med) / inflow
                        f.write(f"  {sp}: {med:.3f} [{ci_low:.3f}, {ci_high:.3f}] mg/L "
                               f"(Removal: {removal:.1f}%)\n")
                    else:
                        f.write(f"  {sp}: {med:.3f} [{ci_low:.3f}, {ci_high:.3f}] mg/L\n")

        f.write("\n" + "-"*80 + "\n")
        f.write("REMOVAL SUMMARY (Inflow to SZ Outflow):\n")
        f.write("-"*80 + "\n")

        total_n_in = (prediction_inflow.get('NH4_N', 0) +
                      prediction_inflow.get('NO2_N', 0) +
                      prediction_inflow.get('NO3_N', 0))

        sz_nh4 = np.median(emc['saturated']['NH4_N']) if emc['saturated']['NH4_N'] else 0
        sz_no2 = np.median(emc['saturated']['NO2_N']) if emc['saturated']['NO2_N'] else 0
        sz_no3 = np.median(emc['saturated']['NO3_N']) if emc['saturated']['NO3_N'] else 0
        total_n_out = sz_nh4 + sz_no2 + sz_no3

        if total_n_in > 0:
            total_n_removal = 100 * (total_n_in - total_n_out) / total_n_in
            f.write(f"  Total N Inflow: {total_n_in:.3f} mg/L\n")
            f.write(f"  Total N Outflow: {total_n_out:.3f} mg/L\n")
            f.write(f"  Total N Removal: {total_n_removal:.1f}%\n")

        f.write("\n" + "-"*80 + "\n")
        f.write("ASSUMPTIONS:\n")
        f.write("-"*80 + "\n")
        f.write("  - Calibrated parameters apply to new inflow conditions\n")
        f.write("  - Similar biofilm state as calibration experiment\n")
        f.write("  - Flow patterns same as calibration dataset\n")
        f.write("  - Temperature and other environmental conditions similar\n")

        f.write("\n" + "="*80 + "\n")
        f.write("END OF PREDICTION REPORT\n")
        f.write("="*80 + "\n")

    print("Saved: prediction_report.txt")

def plot_dry_duration_sweep(sweep_results, exp_data_dict, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    durations = sweep_results['dry_durations']
    emc_res = sweep_results['emc_results']
    inflow = sweep_results['inflow']

    species_list = ['NH4_N', 'NO2_N', 'NO3_N']
    species_titles = {'NH4_N': 'NH₄-N', 'NO2_N': 'NO₂-N', 'NO3_N': 'NO₃-N'}
    zone_colors = {'unsaturated': '#2E7D32', 'saturated': '#1565C0'}
    zone_labels = {'unsaturated': 'USZ Outflow', 'saturated': 'SZ Outflow'}
    exp_markers = {'unsaturated': 's', 'saturated': 'o'}

    obs_duration_styles = {}
    obs_color_palette = ['#D32F2F', '#FF6F00', '#6A1B9A', '#00838F', '#33691E']
    obs_marker_list = ['D', '^', 'v', 'p', 'h']
    sorted_exp_durs = sorted(exp_data_dict.keys())
    for idx_d, d in enumerate(sorted_exp_durs):
        obs_duration_styles[d] = {
            'color': obs_color_palette[idx_d % len(obs_color_palette)],
            'marker_usz': 's',   # square for USZ
            'marker_sz': 'o',    # circle for SZ
        }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    for col, sp in enumerate(species_list):
        ax = axes[col]

        for zone in ['unsaturated', 'saturated']:
            medians = []
            ci_low = []
            ci_high = []
            valid_durs = []

            for dur in durations:
                vals = emc_res[dur][zone][sp]
                if len(vals) >= 3:
                    medians.append(np.median(vals))
                    ci_low.append(np.percentile(vals, 2.5))
                    ci_high.append(np.percentile(vals, 97.5))
                    valid_durs.append(dur)

            if valid_durs:
                medians = np.array(medians)
                ci_low = np.array(ci_low)
                ci_high = np.array(ci_high)

                ax.fill_between(valid_durs, ci_low, ci_high,
                                alpha=0.15, color=zone_colors[zone])
                ax.plot(valid_durs, medians, '-', color=zone_colors[zone],
                        linewidth=2.0, label=f'{zone_labels[zone]} (model)',
                        zorder=5)

            for exp_dur, exp_data in exp_data_dict.items():
                if exp_data is not None:
                    style = obs_duration_styles[exp_dur]
                    exp_mean = exp_data['averages'][zone][sp]
                    exp_std = exp_data['std'][zone].get(sp, 0)
                    mk = style['marker_usz'] if zone == 'unsaturated' else style['marker_sz']
                    ax.errorbar(exp_dur, exp_mean, yerr=exp_std,
                                fmt=mk, color=style['color'],
                                markersize=10, markeredgecolor='black',
                                markeredgewidth=1.0, capsize=4, capthick=1.5,
                                elinewidth=1.5, zorder=10,
                                label=f'{zone_labels[zone]} (obs {exp_dur:.0f}h)')

        inflow_val = inflow.get(sp, 0)
        if inflow_val > 0.01:
            ax.axhline(inflow_val, color='gray', linestyle='--', linewidth=1.0,
                       alpha=0.6, label=f'Inflow ({inflow_val:.1f})')

        ax.set_xlabel('Dry Phase Duration (hours)')
        ax.set_ylabel('Concentration (mg/L)')
        ax.set_title(species_titles[sp])
        ax.set_xlim(0, max(durations) + 5)
        ax.set_ylim(bottom=0)
        if sp == 'NH4_N':
            ax.set_ylim(0, NH4_YLIM_USZ)

        if col == 0:
            ax.legend(fontsize=8, loc='best', framealpha=0.8)

    fig.suptitle('EMC vs Dry-Phase Duration\n'
                 '(Same kinetics, variable integration time — 95% CI shaded)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(fig)
    plt.savefig(os.path.join(output_dir, 'dry_duration_sweep_emc.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: dry_duration_sweep_emc.png")

    fig, ax = plt.subplots(figsize=(8, 5.5))

    inflow_nh4 = inflow.get('NH4_N', 33.0)

    for zone in ['unsaturated', 'saturated']:
        medians = []
        ci_low = []
        ci_high = []
        valid_durs = []

        for dur in durations:
            vals = emc_res[dur][zone]['NH4_N']
            if len(vals) >= 3 and inflow_nh4 > 0:
                removals = [100.0 * (inflow_nh4 - v) / inflow_nh4 for v in vals]
                medians.append(np.median(removals))
                ci_low.append(np.percentile(removals, 2.5))
                ci_high.append(np.percentile(removals, 97.5))
                valid_durs.append(dur)

        if valid_durs:
            medians = np.array(medians)
            ci_low_arr = np.array(ci_low)
            ci_high_arr = np.array(ci_high)

            ax.fill_between(valid_durs, ci_low_arr, ci_high_arr,
                            alpha=0.15, color=zone_colors[zone])
            ax.plot(valid_durs, medians, '-', color=zone_colors[zone],
                    linewidth=2.0, label=f'{zone_labels[zone]} (model)',
                    zorder=5)

        for exp_dur, exp_data in exp_data_dict.items():
            if exp_data is not None and inflow_nh4 > 0:
                style = obs_duration_styles[exp_dur]
                obs_conc = exp_data['averages'][zone]['NH4_N']
                obs_removal = 100.0 * (inflow_nh4 - obs_conc) / inflow_nh4
                mk = style['marker_usz'] if zone == 'unsaturated' else style['marker_sz']
                ax.plot(exp_dur, obs_removal, mk,
                        color=style['color'], markersize=10,
                        markeredgecolor='black', markeredgewidth=1.0,
                        zorder=10, label=f'{zone_labels[zone]} (obs {exp_dur:.0f}h)')

    ax.set_xlabel('Dry Phase Duration (hours)')
    ax.set_ylabel('NH₄-N Removal (%)')
    ax.set_title('NH₄-N Removal Efficiency vs Dry-Phase Duration')
    ax.set_xlim(0, max(durations) + 5)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9, loc='lower right', framealpha=0.8)
    ax.axhline(100, color='gray', linestyle=':', alpha=0.3)

    plt.tight_layout()
    apply_bold_ticks(fig)
    plt.savefig(os.path.join(output_dir, 'dry_duration_sweep_removal.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: dry_duration_sweep_removal.png")

    sz_batch = sweep_results.get('sz_batch_end', {})
    if sz_batch:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        sp_colors = {'NH4_N': '#D32F2F', 'NO2_N': '#FF9800', 'NO3_N': '#1565C0'}

        for col, sp in enumerate(species_list):
            ax = axes[col]
            medians = []
            ci_low = []
            ci_high = []
            valid_durs = []

            for dur in durations:
                vals = sz_batch.get(dur, {}).get(sp, [])
                if len(vals) >= 3:
                    medians.append(np.median(vals))
                    ci_low.append(np.percentile(vals, 2.5))
                    ci_high.append(np.percentile(vals, 97.5))
                    valid_durs.append(dur)

            if valid_durs:
                ax.fill_between(valid_durs, ci_low, ci_high,
                                alpha=0.2, color=sp_colors[sp])
                ax.plot(valid_durs, medians, '-o', color=sp_colors[sp],
                        linewidth=2.0, markersize=5)

            obs_star_colors = ['#D32F2F', '#FF6F00', '#6A1B9A', '#00838F', '#33691E']
            obs_star_markers = ['*', 'h', 'p', 'D', '^']
            for idx_exp, (exp_dur, exp_data) in enumerate(sorted(exp_data_dict.items())):
                if exp_data is not None:
                    obs_val = exp_data['averages']['saturated'][sp]
                    sc = obs_star_colors[idx_exp % len(obs_star_colors)]
                    sm = obs_star_markers[idx_exp % len(obs_star_markers)]
                    ax.plot(exp_dur, obs_val, sm, color=sc,
                            markersize=14, markeredgecolor='black',
                            markeredgewidth=0.8, zorder=10,
                            label=f'Obs SZ EMC ({exp_dur:.0f}h)')

            ax.set_xlabel('Dry Phase Duration (hours)')
            ax.set_ylabel('Concentration (mg/L)')
            ax.set_title(f'SZ Porewater {species_titles[sp]} (end of dry)')
            ax.set_xlim(0, max(durations) + 5)
            ax.set_ylim(bottom=0)
            if sp == 'NH4_N':
                ax.set_ylim(0, NH4_YLIM_SZ)
            ax.legend(fontsize=8, loc='best')

        fig.suptitle('SZ Batch Reactor: Approach to Equilibrium\n'
                     '(Porewater concentration at end of dry phase)',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        apply_bold_ticks(fig)
        plt.savefig(os.path.join(output_dir, 'dry_duration_sweep_sz_batch.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: dry_duration_sweep_sz_batch.png")

def save_dry_duration_sweep_csv(sweep_results, exp_data_dict, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    rows = []

    for dur in sweep_results['dry_durations']:
        n_ok = sweep_results['n_successful'].get(dur, 0)

        for zone in ['unsaturated', 'saturated']:
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                vals = sweep_results['emc_results'][dur][zone][sp]
                inflow_val = sweep_results['inflow'].get(sp, 0)

                row = {
                    'dry_duration_hr': dur,
                    'zone': zone.upper(),
                    'species': sp,
                    'n_samples': len(vals),
                    'n_successful': n_ok,
                }

                if vals:
                    row['median'] = np.median(vals)
                    row['mean'] = np.mean(vals)
                    row['std'] = np.std(vals)
                    row['ci_2.5'] = np.percentile(vals, 2.5)
                    row['ci_97.5'] = np.percentile(vals, 97.5)
                    if inflow_val > 0:
                        row['removal_pct'] = 100.0 * (inflow_val - np.median(vals)) / inflow_val
                    else:
                        row['removal_pct'] = float('nan')
                else:
                    for k in ['median', 'mean', 'std', 'ci_2.5', 'ci_97.5', 'removal_pct']:
                        row[k] = float('nan')

                obs_val = float('nan')
                for exp_dur, exp_data in exp_data_dict.items():
                    if abs(exp_dur - dur) < 0.5 and exp_data is not None:
                        obs_val = exp_data['averages'][zone][sp]
                row['observed'] = obs_val

                rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, 'dry_duration_sweep_results.csv')
    df.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"Saved: dry_duration_sweep_results.csv")
    return df

def plot_process_contributions_combined(sweep_results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    pc = sweep_results.get('process_contributions') or {}
    if not pc:
        print("No process-contribution data to plot (combined).")
        return

    hrts = sorted(pc.keys())
    zones = ['USZ', 'SZ']

    C_NIT = '#378ADD'
    C_DEN = '#1D9E75'
    C_AMX = '#7F77DD'

    left_specs = [
        ('TN removal share', 'TN share (%)',
         'TN_pct_by_denitrification', 'TN_pct_by_anammox',
         (C_DEN, C_AMX), ('Denitrification', 'Anammox'), True),
        ('TN removed', 'TN removed (mg N / L)',
         'TN_mass_by_denitrification_mgL', 'TN_mass_by_anammox_mgL',
         (C_DEN, C_AMX), ('Denitrification', 'Anammox'), False),
        ('NH\u2084 consumption share', 'NH\u2084 share (%)',
         'NH4_pct_by_nitrification', 'NH4_pct_by_anammox',
         (C_NIT, C_AMX), ('Nitrification', 'Anammox'), True),
        ('NH\u2084 consumed', 'NH\u2084 consumed (mg N / L)',
         'NH4_mass_by_nitrification_mgL', 'NH4_mass_by_anammox_mgL',
         (C_NIT, C_AMX), ('Nitrification', 'Anammox'), False),
    ]

    right_specs = [
        ('N\u2082 production share', 'N\u2082 share (%)',
         'N2_pct_by_denitrification', 'N2_pct_by_anammox',
         (C_DEN, C_AMX), ('Denitrification', 'Anammox'), True),
        ('N\u2082 produced', 'N\u2082 produced (mg N\u2082-N / L zone water)',
         'N2_mass_by_denitrification_mgN_per_L', 'N2_mass_by_anammox_mgN_per_L',
         (C_DEN, C_AMX), ('Denitrification', 'Anammox'), False),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(20, 14), sharex='col')
    fig.suptitle(
        'Model-estimated process contributions — Per-scenario TN / NH\u2084 '
        '(left) vs. N\u2082 production (right) — by zone × HRT',
        fontsize=14, fontweight='bold', y=0.995)

    def _safe(v):
        return v if (v is not None and np.isfinite(v)) else 0.0

    def _draw_block(ax, src_dict, x_labels, row_spec, row_max):
        (_, ylab, k1, k2, cols, labs, is_pct) = row_spec
        x_idx = np.arange(len(x_labels), dtype=float)
        bar_w = 0.36
        offset = bar_w / 2 + 0.01

        med_L = [_safe(src_dict[h][k1]['median']) for h in x_labels]
        med_R = [_safe(src_dict[h][k2]['median']) for h in x_labels]
        q05_L = [_safe(src_dict[h][k1]['q05'])    for h in x_labels]
        q95_L = [_safe(src_dict[h][k1]['q95'])    for h in x_labels]
        q05_R = [_safe(src_dict[h][k2]['q05'])    for h in x_labels]
        q95_R = [_safe(src_dict[h][k2]['q95'])    for h in x_labels]
        errL = [[max(0.0, m - lo) for m, lo in zip(med_L, q05_L)],
                [max(0.0, hi - m) for m, hi in zip(med_L, q95_L)]]
        errR = [[max(0.0, m - lo) for m, lo in zip(med_R, q05_R)],
                [max(0.0, hi - m) for m, hi in zip(med_R, q95_R)]]

        b1 = ax.bar(x_idx - offset, med_L, bar_w, yerr=errL, capsize=4,
                    color=cols[0], edgecolor='black', linewidth=0.6,
                    error_kw=dict(ecolor='black', lw=0.8), label=labs[0])
        b2 = ax.bar(x_idx + offset, med_R, bar_w, yerr=errR, capsize=4,
                    color=cols[1], edgecolor='black', linewidth=0.6,
                    error_kw=dict(ecolor='black', lw=0.8), label=labs[1])

        label_hdr = max(row_max, 1e-9) * 0.03
        for bar, m, hi in zip(b1, med_L, q95_L):
            if m > 0 or hi > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        max(hi, m) + label_hdr,
                        f'{m:.1f}' + ('%' if is_pct else ''),
                        ha='center', va='bottom', fontsize=8, fontweight='bold')
        for bar, m, hi in zip(b2, med_R, q95_R):
            if m > 0 or hi > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        max(hi, m) + label_hdr,
                        f'{m:.1f}' + ('%' if is_pct else ''),
                        ha='center', va='bottom', fontsize=8, fontweight='bold')

        ax.set_xticks(x_idx)
        ax.set_xticklabels([f'{int(h)}h' for h in x_labels], fontsize=10)
        for _sp in ('top', 'right', 'bottom', 'left'):
            ax.spines[_sp].set_visible(True)
            ax.spines[_sp].set_linewidth(0.8)
            ax.spines[_sp].set_color('black')
        ax.grid(False)
        if is_pct:
            ax.set_ylim(0, 115)
        else:
            ax.set_ylim(0, row_max * 1.25 if row_max > 0 else 1.0)

    for r, spec in enumerate(left_specs):
        (row_title, ylab, k1, k2, cols, labs, is_pct) = spec
        row_max = 0.0
        for h, zdict in pc.items():
            for zone in zones:
                for k in (k1, k2):
                    v = zdict[zone].get(k, {}).get('q95', 0.0)
                    if v is not None and np.isfinite(v):
                        row_max = max(row_max, v)

        for c_off, zone in enumerate(zones):
            ax = axes[r, c_off]
            src = {h: pc[h][zone] for h in hrts}
            _draw_block(ax, src, hrts, spec, row_max)
            if c_off == 0:
                ax.set_ylabel(ylab, fontsize=10, fontweight='bold')
            ax.set_title(f'{zone} — {row_title}\n(per-scenario HRT)',
                         fontsize=10, fontweight='bold')
            if r == 0 and c_off == 1:
                ax.legend(loc='upper right', framealpha=0.95, fontsize=9)
            if r == 2 and c_off == 1:
                ax.legend(loc='upper right', framealpha=0.95, fontsize=9)

    for r, spec in enumerate(right_specs):
        (row_title, ylab, k1, k2, cols, labs, is_pct) = spec
        row_max = 0.0
        for h, zdict in pc.items():
            for zone in zones:
                for k in (k1, k2):
                    v = zdict[zone].get(k, {}).get('q95', 0.0)
                    if v is not None and np.isfinite(v):
                        row_max = max(row_max, v)

        for c_off, zone in enumerate(zones):
            ax = axes[r, 2 + c_off]
            src = {h: pc[h][zone] for h in hrts}
            _draw_block(ax, src, hrts, spec, row_max)
            if c_off == 0:
                ax.set_ylabel(ylab, fontsize=10, fontweight='bold')
            ax.set_title(f'{zone} — {row_title}\n(N\u2082 production breakdown)',
                         fontsize=10, fontweight='bold')
            if r == 0 and c_off == 1:
                ax.legend(loc='upper right', framealpha=0.95, fontsize=9)

    _zv_by_hrt = sweep_results.get('zone_water_volumes_mL') or {}

    def _V_for_hrt(h):
        entry = _zv_by_hrt.get(float(h)) or _zv_by_hrt.get(h) or {}
        V_usz = float(entry.get('V_usz_mean_mL', 50000.0))
        V_sz  = float(entry.get('V_sz_mean_mL',  100000.0))
        return V_usz / 1000.0, V_sz / 1000.0

    def _totsys_stats(pc_hrt, k_den, k_amx, hrt):
        wU, wS = _V_for_hrt(hrt)
        usz_den = _safe(pc_hrt['USZ'].get(k_den, {}).get('median'))
        sz_den  = _safe(pc_hrt['SZ' ].get(k_den, {}).get('median'))
        usz_amx = _safe(pc_hrt['USZ'].get(k_amx, {}).get('median'))
        sz_amx  = _safe(pc_hrt['SZ' ].get(k_amx, {}).get('median'))
        return (usz_den * wU + sz_den * wS,
                usz_amx * wU + sz_amx * wS)

    def _totsys_err(pc_hrt, k_den, k_amx, which, hrt):
        wU, wS = _V_for_hrt(hrt)
        usz_d = _safe(pc_hrt['USZ'].get(k_den, {}).get(which))
        sz_d  = _safe(pc_hrt['SZ' ].get(k_den, {}).get(which))
        usz_a = _safe(pc_hrt['USZ'].get(k_amx, {}).get(which))
        sz_a  = _safe(pc_hrt['SZ' ].get(k_amx, {}).get(which))
        return (usz_d * wU + sz_d * wS,
                usz_a * wU + sz_a * wS)

    for _r in (2, 3):
        for _c in (2, 3):
            axes[_r, _c].remove()
    gs = axes[0, 0].get_gridspec()
    ax_ts_pct  = fig.add_subplot(gs[2, 2:4])
    ax_ts_mass = fig.add_subplot(gs[3, 2:4])

    def _draw_totsys(ax, k_den_key, k_amx_key, ylab, title, is_pct):
        x_idx = np.arange(len(hrts), dtype=float)
        bar_w = 0.36
        offset = bar_w / 2 + 0.01

        if is_pct:
            den_mass_k = 'N2_mass_by_denitrification_mgN_per_L'
            amx_mass_k = 'N2_mass_by_anammox_mgN_per_L'
            med_D, med_A = [], []
            for h in hrts:
                d_sum, a_sum = _totsys_stats(pc[h], den_mass_k, amx_mass_k, h)
                tot = d_sum + a_sum
                med_D.append(100.0 * d_sum / tot if tot > 1e-12 else 0.0)
                med_A.append(100.0 * a_sum / tot if tot > 1e-12 else 0.0)
            err_D = [[0.0]*len(hrts), [0.0]*len(hrts)]
            err_A = [[0.0]*len(hrts), [0.0]*len(hrts)]
            row_max_local = 100.0
        else:
            med_D, med_A, err_D_lo, err_D_hi, err_A_lo, err_A_hi = [], [], [], [], [], []
            for h in hrts:
                d_med, a_med = _totsys_stats(pc[h], k_den_key, k_amx_key, h)
                d_lo,  a_lo  = _totsys_err  (pc[h], k_den_key, k_amx_key, 'q05', h)
                d_hi,  a_hi  = _totsys_err  (pc[h], k_den_key, k_amx_key, 'q95', h)
                med_D.append(d_med); med_A.append(a_med)
                err_D_lo.append(max(0.0, d_med - d_lo))
                err_D_hi.append(max(0.0, d_hi - d_med))
                err_A_lo.append(max(0.0, a_med - a_lo))
                err_A_hi.append(max(0.0, a_hi - a_med))
            err_D = [err_D_lo, err_D_hi]
            err_A = [err_A_lo, err_A_hi]
            row_max_local = max(max(med_D + med_A + [v for v in
                [d + eh for d, eh in zip(med_D, err_D_hi)] +
                [a + eh for a, eh in zip(med_A, err_A_hi)]]), 1e-9)

        b1 = ax.bar(x_idx - offset, med_D, bar_w, yerr=err_D, capsize=4,
                    color=C_DEN, edgecolor='black', linewidth=0.6,
                    error_kw=dict(ecolor='black', lw=0.8), label='Denitrification')
        b2 = ax.bar(x_idx + offset, med_A, bar_w, yerr=err_A, capsize=4,
                    color=C_AMX, edgecolor='black', linewidth=0.6,
                    error_kw=dict(ecolor='black', lw=0.8), label='Anammox')

        label_hdr = max(row_max_local, 1e-9) * 0.03
        for bar, m in zip(b1, med_D):
            ax.text(bar.get_x() + bar.get_width()/2, m + label_hdr,
                    f'{m:.1f}' + ('%' if is_pct else ''),
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
        for bar, m in zip(b2, med_A):
            ax.text(bar.get_x() + bar.get_width()/2, m + label_hdr,
                    f'{m:.1f}' + ('%' if is_pct else ''),
                    ha='center', va='bottom', fontsize=8, fontweight='bold')

        ax.set_xticks(x_idx)
        ax.set_xticklabels([f'{int(h)}h' for h in hrts], fontsize=10)
        for _sp in ('top', 'right', 'bottom', 'left'):
            ax.spines[_sp].set_visible(True)
            ax.spines[_sp].set_linewidth(0.8)
            ax.spines[_sp].set_color('black')
        ax.grid(False)
        if is_pct:
            ax.set_ylim(0, 115)
        else:
            ax.set_ylim(0, row_max_local * 1.25 if row_max_local > 0 else 1.0)
        ax.set_ylabel(ylab, fontsize=10, fontweight='bold')
        ax.set_title(title, fontsize=10, fontweight='bold')

    _draw_totsys(ax_ts_pct,
                 'N2_mass_by_denitrification_mgN_per_L', 'N2_mass_by_anammox_mgN_per_L',
                 'N\u2082 share (%)',
                 'Total system (USZ + SZ) — N\u2082 production share\n(mass-weighted across zones, per-HRT)',
                 is_pct=True)
    ax_ts_pct.legend(loc='upper right', framealpha=0.95, fontsize=9)

    _usz_per_hrt = []
    for _h in hrts:
        _entry = _zv_by_hrt.get(float(_h)) or _zv_by_hrt.get(_h) or {}
        _usz_per_hrt.append(f"{int(_h)}h:{_entry.get('V_usz_mean_mL', 50000.0):.0f}")
    _vsz_val = float((_zv_by_hrt.get(float(hrts[0])) or _zv_by_hrt.get(hrts[0]) or
                      {}).get('V_sz_mean_mL', 100000.0)) if hrts else 100000.0
    _draw_totsys(ax_ts_mass,
                 'N2_mass_by_denitrification_mgN_per_L', 'N2_mass_by_anammox_mgN_per_L',
                 'N\u2082 produced (mg N\u2082-N)',
                 'Total system (USZ + SZ) — N\u2082 produced\n'
                 f'(absolute mg; V_usz per HRT: {", ".join(_usz_per_hrt)} mL; V_sz={_vsz_val:.0f} mL)',
                 is_pct=False)

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    try:
        apply_bold_ticks(plt.gcf())
    except NameError:
        pass
    filepath = os.path.join(output_dir, 'process_contributions_combined.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: process_contributions_combined.png")

    import pandas as pd
    n2_rows = []
    n2_keys = ['N2_mass_produced_mgN_per_L',
               'N2_mass_by_denitrification_mgN_per_L',
               'N2_mass_by_anammox_mgN_per_L',
               'N2_pct_by_denitrification',
               'N2_pct_by_anammox']
    for hrt in hrts:
        for zone in zones:
            mb = pc[hrt][zone]
            row = {'HRT_h': hrt, 'zone': zone,
                   'n_samples': mb.get('N2_pct_by_anammox', {}).get('n', 0)}
            for key in n2_keys:
                if key in mb:
                    row[f'{key}_median'] = mb[key]['median']
                    row[f'{key}_q05']    = mb[key]['q05']
                    row[f'{key}_q95']    = mb[key]['q95']
            n2_rows.append(row)
        k_den = 'N2_mass_by_denitrification_mgN_per_L'
        k_amx = 'N2_mass_by_anammox_mgN_per_L'
        den_med, amx_med = _totsys_stats(pc[hrt], k_den, k_amx, hrt)
        den_lo,  amx_lo  = _totsys_err  (pc[hrt], k_den, k_amx, 'q05', hrt)
        den_hi,  amx_hi  = _totsys_err  (pc[hrt], k_den, k_amx, 'q95', hrt)
        tot_med = den_med + amx_med
        pct_den = 100.0 * den_med / tot_med if tot_med > 1e-12 else float('nan')
        pct_amx = 100.0 * amx_med / tot_med if tot_med > 1e-12 else float('nan')
        _zv_hrt = _zv_by_hrt.get(float(hrt)) or _zv_by_hrt.get(hrt) or {}
        _V_usz_used = float(_zv_hrt.get('V_usz_mean_mL', 50000.0))
        _V_sz_used  = float(_zv_hrt.get('V_sz_mean_mL',  100000.0))
        n2_rows.append({
            'HRT_h': hrt, 'zone': 'TotalSystem',
            'n_samples': pc[hrt]['USZ'].get('N2_pct_by_anammox', {}).get('n', 0),
            'V_usz_mean_mL': _V_usz_used, 'V_sz_mean_mL': _V_sz_used,
            'V_usz_wet_mean_mL': float(_zv_hrt.get('V_usz_wet_mean_mL', float('nan'))),
            'V_usz_dry_mL':      float(_zv_hrt.get('V_usz_dry_mL',      float('nan'))),
            'T_wet_s':           float(_zv_hrt.get('T_wet_s',           float('nan'))),
            'T_dry_s':           float(_zv_hrt.get('T_dry_s',           float('nan'))),
            'N2_mass_by_denitrification_mgN_median': den_med,
            'N2_mass_by_denitrification_mgN_q05':    den_lo,
            'N2_mass_by_denitrification_mgN_q95':    den_hi,
            'N2_mass_by_anammox_mgN_median':         amx_med,
            'N2_mass_by_anammox_mgN_q05':            amx_lo,
            'N2_mass_by_anammox_mgN_q95':            amx_hi,
            'N2_mass_total_mgN_median':              tot_med,
            'N2_pct_by_denitrification_median':      pct_den,
            'N2_pct_by_anammox_median':              pct_amx,
        })
    if n2_rows:
        pd.DataFrame(n2_rows).to_csv(
            os.path.join(output_dir, 'n2_production_by_hrt_zone.csv'),
            index=False, float_format='%.4f')
        print("Saved: n2_production_by_hrt_zone.csv")

def plot_process_contributions_split(sweep_results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    pc = sweep_results.get('process_contributions') or {}
    if not pc:
        print("No process-contribution data to plot (split).")
        return

    hrts = sorted(pc.keys())
    zones = ['USZ', 'SZ']

    PAL_TN  = {'L': '#2E8B57', 'R': '#8B4789'}   # sea green + orchid
    PAL_NH4 = {'L': '#1F77B4', 'R': '#E67E22'}   # steel blue + burnt orange
    PAL_N2  = {'L': '#C0392B', 'R': '#16A085'}   # crimson + teal
    PAL_TS  = {'L': '#34495E', 'R': '#D35400'}   # dark slate + deep orange

    def _safe(v):
        return v if (v is not None and np.isfinite(v)) else 0.0

    def _draw_pair(ax, src, k1, k2, c_L, c_R, lab_L, lab_R,
                   is_pct, row_max_fixed=None, show_legend=False):
        x_idx = np.arange(len(hrts), dtype=float)
        bar_w = 0.36
        offset = bar_w / 2 + 0.01

        med_L = [_safe(src[h][k1]['median']) for h in hrts]
        med_R = [_safe(src[h][k2]['median']) for h in hrts]
        q25_L = [_safe(src[h][k1].get('q25', src[h][k1].get('q05'))) for h in hrts]
        q75_L = [_safe(src[h][k1].get('q75', src[h][k1].get('q95'))) for h in hrts]
        q25_R = [_safe(src[h][k2].get('q25', src[h][k2].get('q05'))) for h in hrts]
        q75_R = [_safe(src[h][k2].get('q75', src[h][k2].get('q95'))) for h in hrts]
        errL = [[max(0.0, m - lo) for m, lo in zip(med_L, q25_L)],
                [max(0.0, hi - m) for m, hi in zip(med_L, q75_L)]]
        errR = [[max(0.0, m - lo) for m, lo in zip(med_R, q25_R)],
                [max(0.0, hi - m) for m, hi in zip(med_R, q75_R)]]

        ax.bar(x_idx - offset, med_L, bar_w, yerr=errL, capsize=4,
               color=c_L, edgecolor='black', linewidth=0.6,
               error_kw=dict(ecolor='black', lw=0.8), label=lab_L)
        ax.bar(x_idx + offset, med_R, bar_w, yerr=errR, capsize=4,
               color=c_R, edgecolor='black', linewidth=0.6,
               error_kw=dict(ecolor='black', lw=0.8), label=lab_R)

        row_max = row_max_fixed if row_max_fixed is not None else \
            max(max(q75_L + q75_R + med_L + med_R + [0.0]), 1e-9)

        ax.set_xticks(x_idx)
        ax.set_xticklabels([f'{int(h)}h' for h in hrts], fontsize=10)
        for _sp in ('top', 'right', 'bottom', 'left'):
            ax.spines[_sp].set_visible(True)
            ax.spines[_sp].set_linewidth(0.8)
            ax.spines[_sp].set_color('black')
        ax.grid(False)
        if is_pct:
            ax.set_ylim(0, 115)
        else:
            ax.set_ylim(0, row_max * 1.25 if row_max > 0 else 1.0)
        if show_legend:
            ax.legend(loc='upper right', framealpha=0.95, fontsize=9)

    def _make_2x2(specs, pal, suptitle, fname):
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        fig.suptitle(suptitle, fontsize=13, fontweight='bold', y=0.995)
        for r, (title, ylab, k1, k2, lab_L, lab_R, is_pct) in enumerate(specs):
            row_max = 0.0
            for h in hrts:
                for zone in zones:
                    for k in (k1, k2):
                        v = pc[h][zone].get(k, {}).get('q95', 0.0)
                        if v is not None and np.isfinite(v):
                            row_max = max(row_max, v)
            for c, zone in enumerate(zones):
                ax = axes[r, c]
                src = {h: pc[h][zone] for h in hrts}
                _draw_pair(ax, src, k1, k2, pal['L'], pal['R'],
                           lab_L, lab_R, is_pct,
                           row_max_fixed=row_max,
                           show_legend=(r == 0 and c == 1))
                if c == 0:
                    ax.set_ylabel(ylab, fontsize=10, fontweight='bold')
                ax.set_title(f'{zone} — {title}', fontsize=10, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        try:
            apply_bold_ticks(fig)
        except NameError:
            pass
        path = os.path.join(output_dir, fname)
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {fname}")

    _make_2x2(
        specs=[
            ('TN removal share', 'TN share (%)',
             'TN_pct_by_denitrification', 'TN_pct_by_anammox',
             'Denitrification', 'Anammox', True),
            ('TN removed', 'TN removed (mg N / L)',
             'TN_mass_by_denitrification_mgL', 'TN_mass_by_anammox_mgL',
             'Denitrification', 'Anammox', False),
        ],
        pal=PAL_TN,
        suptitle='TN removal — per-scenario HRT by zone',
        fname='process_contributions_TN.png',
    )

    _make_2x2(
        specs=[
            ('NH\u2084 consumption share', 'NH\u2084 share (%)',
             'NH4_pct_by_nitrification', 'NH4_pct_by_anammox',
             'Nitrification', 'Anammox', True),
            ('NH\u2084 consumed', 'NH\u2084 consumed (mg N / L)',
             'NH4_mass_by_nitrification_mgL', 'NH4_mass_by_anammox_mgL',
             'Nitrification', 'Anammox', False),
        ],
        pal=PAL_NH4,
        suptitle='NH\u2084 consumption — per-scenario HRT by zone',
        fname='process_contributions_NH4.png',
    )

    _make_2x2(
        specs=[
            ('N\u2082 production share', 'N\u2082 share (%)',
             'N2_pct_by_denitrification', 'N2_pct_by_anammox',
             'Denitrification', 'Anammox', True),
            ('N\u2082 produced', 'N\u2082 produced (mg N\u2082-N / L zone water)',
             'N2_mass_by_denitrification_mgN_per_L', 'N2_mass_by_anammox_mgN_per_L',
             'Denitrification', 'Anammox', False),
        ],
        pal=PAL_N2,
        suptitle='N\u2082 production — per-scenario HRT by zone',
        fname='process_contributions_N2_byzone.png',
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.suptitle('N\u2082 production — total system (USZ + SZ)',
                 fontsize=13, fontweight='bold', y=1.00)

    k_den = 'N2_mass_by_denitrification_mgN_per_L'
    k_amx = 'N2_mass_by_anammox_mgN_per_L'

    _zv_by_hrt = sweep_results.get('zone_water_volumes_mL') or {}

    def _V_for_hrt_split(h):
        entry = _zv_by_hrt.get(float(h)) or _zv_by_hrt.get(h) or {}
        V_usz = float(entry.get('V_usz_mean_mL', 50000.0))
        V_sz  = float(entry.get('V_sz_mean_mL',  100000.0))
        return V_usz / 1000.0, V_sz / 1000.0

    x_idx = np.arange(len(hrts), dtype=float)
    bar_w = 0.36
    offset = bar_w / 2 + 0.01

    med_Dp, med_Ap = [], []
    med_Dm, med_Am = [], []
    eDm_lo, eDm_hi, eAm_lo, eAm_hi = [], [], [], []
    for h in hrts:
        _wU, _wS = _V_for_hrt_split(h)
        u, s = pc[h]['USZ'], pc[h]['SZ']
        d = (_safe(u.get(k_den, {}).get('median')) * _wU
             + _safe(s.get(k_den, {}).get('median')) * _wS)
        a = (_safe(u.get(k_amx, {}).get('median')) * _wU
             + _safe(s.get(k_amx, {}).get('median')) * _wS)
        tot = d + a
        med_Dp.append(100.0 * d / tot if tot > 1e-12 else 0.0)
        med_Ap.append(100.0 * a / tot if tot > 1e-12 else 0.0)
        med_Dm.append(d); med_Am.append(a)
        dlo = (_safe(u.get(k_den, {}).get('q25', u.get(k_den, {}).get('q05'))) * _wU
               + _safe(s.get(k_den, {}).get('q25', s.get(k_den, {}).get('q05'))) * _wS)
        dhi = (_safe(u.get(k_den, {}).get('q75', u.get(k_den, {}).get('q95'))) * _wU
               + _safe(s.get(k_den, {}).get('q75', s.get(k_den, {}).get('q95'))) * _wS)
        alo = (_safe(u.get(k_amx, {}).get('q25', u.get(k_amx, {}).get('q05'))) * _wU
               + _safe(s.get(k_amx, {}).get('q25', s.get(k_amx, {}).get('q05'))) * _wS)
        ahi = (_safe(u.get(k_amx, {}).get('q75', u.get(k_amx, {}).get('q95'))) * _wU
               + _safe(s.get(k_amx, {}).get('q75', s.get(k_amx, {}).get('q95'))) * _wS)
        eDm_lo.append(max(0.0, d - dlo)); eDm_hi.append(max(0.0, dhi - d))
        eAm_lo.append(max(0.0, a - alo)); eAm_hi.append(max(0.0, ahi - a))

    ax = axes[0]
    ax.bar(x_idx - offset, med_Dp, bar_w,
           color=PAL_TS['L'], edgecolor='black', linewidth=0.6,
           label='Denitrification')
    ax.bar(x_idx + offset, med_Ap, bar_w,
           color=PAL_TS['R'], edgecolor='black', linewidth=0.6,
           label='Anammox')
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f'{int(h)}h' for h in hrts], fontsize=10)
    for _sp in ('top', 'right', 'bottom', 'left'):
        ax.spines[_sp].set_visible(True)
        ax.spines[_sp].set_linewidth(0.8)
        ax.spines[_sp].set_color('black')
    ax.grid(False)
    ax.set_ylim(0, 115)
    ax.set_ylabel('N\u2082 share (%)', fontsize=10, fontweight='bold')
    ax.set_title('Total system — N\u2082 production share\n(mass-weighted across zones, per-HRT)',
                 fontsize=10, fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.95, fontsize=9)

    ax = axes[1]
    ax.bar(x_idx - offset, med_Dm, bar_w, yerr=[eDm_lo, eDm_hi], capsize=4,
           color=PAL_TS['L'], edgecolor='black', linewidth=0.6,
           error_kw=dict(ecolor='black', lw=0.8), label='Denitrification')
    ax.bar(x_idx + offset, med_Am, bar_w, yerr=[eAm_lo, eAm_hi], capsize=4,
           color=PAL_TS['R'], edgecolor='black', linewidth=0.6,
           error_kw=dict(ecolor='black', lw=0.8), label='Anammox')
    row_max = max(max(
        med_Dm + med_Am +
        [m + e for m, e in zip(med_Dm, eDm_hi)] +
        [m + e for m, e in zip(med_Am, eAm_hi)]), 1e-9)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f'{int(h)}h' for h in hrts], fontsize=10)
    for _sp in ('top', 'right', 'bottom', 'left'):
        ax.spines[_sp].set_visible(True)
        ax.spines[_sp].set_linewidth(0.8)
        ax.spines[_sp].set_color('black')
    ax.grid(False)
    ax.set_ylim(0, row_max * 1.25)
    ax.set_ylabel('N\u2082 produced (mg N\u2082-N)', fontsize=10, fontweight='bold')
    _usz_per_hrt_split = []
    for _h in hrts:
        _e = _zv_by_hrt.get(float(_h)) or _zv_by_hrt.get(_h) or {}
        _usz_per_hrt_split.append(f"{int(_h)}h:{_e.get('V_usz_mean_mL', 50000.0):.0f}")
    _vsz_split = float((_zv_by_hrt.get(float(hrts[0])) or _zv_by_hrt.get(hrts[0]) or
                        {}).get('V_sz_mean_mL', 100000.0)) if hrts else 100000.0
    ax.set_title('Total system — N\u2082 produced\n'
                 f'(absolute mg; V_usz per HRT: {", ".join(_usz_per_hrt_split)} mL; V_sz={_vsz_split:.0f} mL)',
                 fontsize=9, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    try:
        apply_bold_ticks(fig)
    except NameError:
        pass
    path = os.path.join(output_dir, 'process_contributions_TotalSystem.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: process_contributions_TotalSystem.png")

def run_prediction_mode(model, flow_data, config, output_dir):
    print("\n" + "="*80)
    print("PREDICTION MODE")
    print("="*80)

    run_pred = _safe_input("\nDo you want to run prediction mode? (yes/no) [default: yes]: ", "yes")
    if run_pred.lower() not in ['yes', 'y']:
        print("Skipping prediction mode.")
        return

    run_sweep = _safe_input(
        "\nRun dry-duration sweep? (recommended — shows approach to equilibrium)\n"
        "  This uses the SAME calibrated kinetics across all durations.\n"
        "  (yes/no) [default: yes]: ", "yes"
    )

    if run_sweep.lower() in ['yes', 'y']:
        sweep_dir = os.path.join(output_dir, 'Dry_Duration_Sweep')
        os.makedirs(sweep_dir, exist_ok=True)

        custom_dur = _safe_input(
            "  Dry durations (comma-separated) [default: 6,12,18,24,30,36,42,48,60,72,96]: ",
            "6,12,18,24,30,36,42,48,60,72,96"
        )
        try:
            dry_durations = [float(x.strip()) for x in custom_dur.split(',')]
        except ValueError:
            dry_durations = [6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 96]

        n_sweep_samples = int(_safe_input("  Posterior samples per duration [default: 100]: ", "100"))

        exp_data_dict = {}
        for ds in model.all_datasets:
            exp_data_dict[ds['dry_duration']] = ds['exp_data']

        for req_hrt in (24.0, 48.0, 72.0):
            if not any(abs(d - req_hrt) < 0.5 for d in dry_durations):
                dry_durations.append(req_hrt)
        dry_durations = sorted(set(dry_durations))

        sweep_results = model.run_dry_duration_sweep(
            dry_durations=dry_durations,
            n_samples=n_sweep_samples,
            prediction_inflow=None,            # Use calibration inflow
            validation_mode=True,              # modeled USZ EMC drives SZ
            compute_mass_balance=True,         # % TN / % NH4 by process
            mass_balance_hrts=(24.0, 48.0, 72.0),
        )

        if sweep_results is not None:
            plot_dry_duration_sweep(sweep_results, exp_data_dict, sweep_dir)
            sweep_df = save_dry_duration_sweep_csv(sweep_results, exp_data_dict, sweep_dir)
            plot_process_contributions_combined(sweep_results, sweep_dir)
            plot_process_contributions_split(sweep_results, sweep_dir)

            print(f"\n{'='*80}")
            print("DRY-DURATION SWEEP SUMMARY")
            print(f"{'='*80}")
            print(f"\n{'Dur(h)':>7} | {'USZ NH4':>8} {'USZ NO2':>8} {'USZ NO3':>8} | "
                  f"{'SZ NH4':>8} {'SZ NO2':>8} {'SZ NO3':>8} | {'SZ NH4 Rem%':>11}")
            print("-" * 95)

            inflow_nh4 = sweep_results['inflow'].get('NH4_N', 33.0)
            for dur in dry_durations:
                emc = sweep_results['emc_results'][dur]
                usz_nh4 = np.median(emc['unsaturated']['NH4_N']) if emc['unsaturated']['NH4_N'] else float('nan')
                usz_no2 = np.median(emc['unsaturated']['NO2_N']) if emc['unsaturated']['NO2_N'] else float('nan')
                usz_no3 = np.median(emc['unsaturated']['NO3_N']) if emc['unsaturated']['NO3_N'] else float('nan')
                sz_nh4 = np.median(emc['saturated']['NH4_N']) if emc['saturated']['NH4_N'] else float('nan')
                sz_no2 = np.median(emc['saturated']['NO2_N']) if emc['saturated']['NO2_N'] else float('nan')
                sz_no3 = np.median(emc['saturated']['NO3_N']) if emc['saturated']['NO3_N'] else float('nan')
                rem = 100.0 * (inflow_nh4 - sz_nh4) / inflow_nh4 if np.isfinite(sz_nh4) and inflow_nh4 > 0 else float('nan')

                marker = ' *' if dur in exp_data_dict else '  '
                print(f"{dur:6.0f}h{marker}| {usz_nh4:8.2f} {usz_no2:8.3f} {usz_no3:8.2f} | "
                      f"{sz_nh4:8.2f} {sz_no2:8.3f} {sz_no3:8.2f} | {rem:10.1f}%")

            print("-" * 95)
            print("  * = calibration data available at this duration")
            print(f"\nSweep outputs saved to: {sweep_dir}/")
        else:
            print("WARNING: Dry-duration sweep failed.")

    run_single = _safe_input(
        "\nRun single-scenario prediction? (yes/no) [default: yes]: ", "yes"
    )

    if run_single.lower() not in ['yes', 'y']:
        print("\n" + "="*80)
        print("PREDICTION MODE COMPLETED")
        print("="*80)
        return

    while True:
        prediction_scenario = get_prediction_scenario()

        prediction_inflow = {
            'Org_N': prediction_scenario['Org_N'],
            'NH4_N': prediction_scenario['NH4_N'],
            'NO2_N': prediction_scenario['NO2_N'],
            'NO3_N': prediction_scenario['NO3_N'],
            'COD': prediction_scenario['COD'],
            'O2': prediction_scenario['O2']
        }

        safe_name = sanitize_filename(prediction_scenario['name'])
        pred_output_dir = os.path.join(output_dir, f"Prediction_{safe_name}")
        os.makedirs(pred_output_dir, exist_ok=True)

        n_samples = int(_safe_input("Number of Monte Carlo samples [default: 1000]: ", "1000"))

        print("\n" + "-"*80)
        print("RUNNING PREDICTION SIMULATION")
        print("-"*80)
        print(f"Inflow NH4-N: {prediction_inflow['NH4_N']:.2f} mg/L")
        print(f"Dry duration: {prediction_scenario['dry_duration']} hours")
        print(f"Monte Carlo samples: {n_samples}")

        prediction_result = run_prediction_simulation(
            model, prediction_inflow, flow_data,
            prediction_scenario['dry_duration'], config, n_samples
        )

        if prediction_result and prediction_result['n_successful'] > 0:
            print(f"\nSuccessful simulations: {prediction_result['n_successful']}/{prediction_result['n_attempted']}")

            print("\n--- GENERATING PREDICTION OUTPUTS ---")
            summary_df = generate_prediction_summary(prediction_result, prediction_inflow, pred_output_dir)

            print("\n" + "="*80)
            print("PREDICTION RESULTS (with 95% CI)")
            print("="*80)
            print(summary_df.to_string(index=False))
            print("="*80)

            plot_prediction_results(prediction_result, prediction_inflow, pred_output_dir)
            save_prediction_report(prediction_scenario, prediction_result, prediction_inflow,
                                 config, pred_output_dir)

            print(f"\nPrediction results saved to: {pred_output_dir}")
        else:
            print("ERROR: Prediction simulation failed.")

        another = _safe_input("\nRun another prediction scenario? (yes/no) [default: yes]: ", "yes")
        if another.lower() not in ['yes', 'y']:
            break

    print("\n" + "="*80)
    print("PREDICTION MODE COMPLETED")
    print("="*80)

def plot_dry_phase_timeseries(ensemble_result, exp_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    dry_results = ensemble_result.get('dry_results', [])
    if not dry_results:
        return

    species = ['NH4_N', 'NO2_N', 'NO3_N']
    species_titles = {'NH4_N': 'NH\u2084-N', 'NO2_N': 'NO\u2082-N', 'NO3_N': 'NO\u2083-N'}
    zones = ['unsaturated', 'saturated']
    zone_colors = {'unsaturated': '#2E7D32', 'saturated': '#1976D2'}

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for row, zone in enumerate(zones):
        for col, sp in enumerate(species):
            ax = axes[row, col]
            all_times = []
            all_concs = []
            for dr in dry_results:
                if zone in dr and sp in dr[zone]:
                    all_times.append(dr['time_hours'])
                    all_concs.append(dr[zone][sp])

            if not all_concs:
                continue

            common_times = all_times[0]
            interp_concs = np.array([np.interp(common_times, t, c)
                                    for t, c in zip(all_times, all_concs)])

            median = np.median(interp_concs, axis=0)
            p05 = np.percentile(interp_concs, 5, axis=0)
            p95 = np.percentile(interp_concs, 95, axis=0)

            ax.fill_between(common_times, p05, p95, alpha=0.3, color=zone_colors[zone], label='90% CI')
            ax.plot(common_times, median, color=zone_colors[zone], linewidth=2, label='Median')

            ax.set_xlabel('Time (hours)')
            ax.set_ylabel('Concentration (mg/L)')
            ax.set_title(f'{zone.upper()}: {species_titles[sp]}')
            ax.legend(fontsize=8)
            ax.set_ylim(bottom=0)
            if sp == 'NH4_N' and zone in NH4_YLIM:
                ax.set_ylim(0, NH4_YLIM[zone])

    plt.suptitle('DRY PHASE DYNAMICS\n(Uncertainty from MCMC posterior)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    apply_bold_ticks(plt.gcf())
    plt.savefig(os.path.join(output_dir, 'dry_phase_dynamics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: dry_phase_dynamics.png")

    plot_full_cycle_dynamics(ensemble_result, exp_data, output_dir)

def save_process_contributions_csv(sweep_results, output_dir,
                                   fname='process_contributions_mass_balance.csv'):
    import csv as _csv
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, fname)
    pc = (sweep_results or {}).get('process_contributions') or {}

    stat_keys = [
        'TN_pct_by_denitrification', 'TN_pct_by_anammox',
        'TN_mass_by_denitrification_mgL', 'TN_mass_by_anammox_mgL',
        'NH4_pct_by_nitrification', 'NH4_pct_by_anammox',
        'NH4_mass_by_nitrification_mgL', 'NH4_mass_by_anammox_mgL',
        'N2_pct_by_denitrification', 'N2_pct_by_anammox',
        'N2_mass_by_denitrification_mgN', 'N2_mass_by_anammox_mgN',
        'N2_mass_produced_mgN',
    ]
    mass_keys = [k for k in stat_keys if k.endswith(('_mgN', '_mgL'))]

    header = ['HRT_h', 'zone', 'data_basis', 'n_samples', 'zone_water_volume_L']
    for k in stat_keys:
        header += [k + '_median', k + '_q05', k + '_q95']
    header += [k + '_mg_abs' for k in mass_keys]

    obs_hrts = tuple(float(h) for h in
                     ((sweep_results or {}).get('mass_balance_hrts') or sorted(pc.keys())))

    n_rows = 0
    with open(path, 'w', newline='') as f:
        w = _csv.writer(f)
        w.writerow(header)
        for hrt in sorted(pc.keys()):
            V_usz_L, V_sz_L = zone_water_volumes_L(sweep_results, hrt)
            for zone in ('USZ', 'SZ'):
                d = pc[hrt].get(zone, {}) or {}
                V = V_usz_L if zone == 'USZ' else V_sz_L
                basis = ('observed' if any(abs(float(hrt) - o) < 0.5 for o in obs_hrts)
                         else 'extrapolated')
                n_s = (d.get('N2_pct_by_anammox', {}) or {}).get('n', 0)
                row = [f'{float(hrt):.0f}', zone, basis, n_s, f'{V:.6f}']
                for k in stat_keys:
                    st = d.get(k, {}) or {}
                    for q in ('median', 'q05', 'q95'):
                        v = st.get(q)
                        row.append('' if v is None or not np.isfinite(v) else f'{v:.6f}')
                for k in mass_keys:
                    v = (d.get(k, {}) or {}).get('median')
                    row.append('' if v is None or not np.isfinite(v)
                               else f'{v * V:.6f}')
                w.writerow(row)
                n_rows += 1

    if n_rows == 0:
        print(f"  *** WARNING: {fname} written with NO DATA ROWS. "
              f"process_contributions was empty — check that "
              f"compute_mass_balance=True and that mass_balance_hrts is non-empty.")
    else:
        print(f"Saved: {fname}  ({n_rows} rows, "
              f"{len(pc)} HRT(s): {[f'{h:.0f}h' for h in sorted(pc.keys())]})")
    return path

def plot_bootstrap_violin_parameters(bootstrap_result, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    combined = bootstrap_result['all_calibrated_params'].get('combined_10', [])
    if not combined or len(combined) < 3:
        print("WARNING: Insufficient bootstrap iterations for violin plots")
        return

    param_matrix = np.array(combined)
    n_success = len(combined)

    param_names = [
        'k_nit1\nUSZ', 'k_nit1\nSZ', 'k_nit2\nUSZ', 'k_nit2\nSZ',
        'k_den1\nUSZ', 'k_den1\nSZ', 'k_den2\nUSZ', 'k_den2\nSZ',
        'k_anx\nUSZ', 'k_anx\nSZ'
    ]
    colors = ['#2E7D32', '#1565C0'] * 5  # Green=USZ, Blue=SZ alternating

    fig, ax = plt.subplots(figsize=(18, 8))
    fig.suptitle(f'Bootstrap Parameter Distributions (N = {n_success} iterations)\n'
                 f'Violin = full distribution, white dot = median',
                 fontsize=14, fontweight='bold')

    data = [param_matrix[:, i] for i in range(10)]
    parts = ax.violinplot(data, positions=range(1, 11), showmeans=False,
                          showmedians=False, showextrema=False)

    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor('black')
        pc.set_linewidth(0.8)
        pc.set_alpha(0.6)

    bp = ax.boxplot(data, positions=range(1, 11), widths=0.15, patch_artist=False,
                    showfliers=True, medianprops={'color': 'white', 'linewidth': 0},
                    whiskerprops={'linewidth': 1.2}, capprops={'linewidth': 1.2},
                    flierprops={'markersize': 3, 'alpha': 0.5})

    medians = [np.median(d) for d in data]
    ax.scatter(range(1, 11), medians, color='white', s=30, zorder=5, edgecolor='black', linewidth=0.8)

    ax.set_xticks(range(1, 11))
    ax.set_xticklabels(param_names, fontsize=9)
    ax.set_ylabel('Rate Constant (d⁻¹)', fontsize=12)

    for x in [2.5, 4.5, 6.5, 8.5]:
        ax.axvline(x, color='gray', linestyle=':', alpha=0.4)

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='#2E7D32', alpha=0.6, label='USZ'),
                       Patch(facecolor='#1565C0', alpha=0.6, label='SZ')],
              fontsize=10, loc='upper right')

    plt.tight_layout()
    filepath = os.path.join(output_dir, 'bootstrap_violin_parameters.png')
    apply_bold_ticks(plt.gcf())
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: bootstrap_violin_parameters.png")

def main():
    print("=" * 80)
    print("ANAMMOX BIORETENTION MODEL (ASHISH DATA)")
    print("BOOTSTRAP-PRIMARY TWO-STAGE CALIBRATION")
    print("=" * 80)
    print("\nStage 1: SZ kinetics from USZ EMC → 48h batch → SZ EMC (5 params)")
    print("Stage 2: USZ kinetics via spin-up to cyclic steady state (5 params)")
    print("         USZ ICs DERIVED from spin-up (not calibrated)")
    print("         SZ ICs DERIVED from Stage 1 batch output (not calibrated)")
    print(f"Total: 10 calibrated parameters (all kinetics, no ICs)")
    print(f"\nDatasets: 48hr dry (primary) + 24hr dry (secondary)")
    print(f"Inflow: NH4-N=33 mg/L, COD=65 mg/L")
    print(f"\nApproach: Bootstrap with replacement (no biased 100% calibration)")
    print(f"  - Each iteration: resample with replacement → 70/30 OOB split")
    print(f"  - Final parameters: median across bootstrap iterations")
    print(f"  - Validation: out-of-bag predictions (never seen during calibration)")
    print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    config = ANAMMOX_DATASET_CONFIG  # Primary dataset (48hr Yinghui)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    exp_file = os.path.join(base_dir, config['exp_file'])
    exp_data = read_experimental_data_both_zones(exp_file)
    if exp_data is None:
        print("ERROR: Could not load primary experimental data")
        return

    flow_file = os.path.join(base_dir, config['flow_file'])
    flow_data = read_flow_data(flow_file)
    if flow_data is None:
        print("ERROR: Could not load flow data")
        return

    additional_datasets = []
    for add_config in ALL_DATASET_CONFIGS[1:]:  # Skip first (= primary)
        add_exp_file = os.path.join(base_dir, add_config['exp_file'])
        add_exp_data = read_experimental_data_both_zones(add_exp_file)
        if add_exp_data is not None:
            additional_datasets.append((add_exp_data, add_config))
            print(f"  Loaded additional dataset: {add_config['name']}")
        else:
            print(f"  WARNING: Could not load {add_config['exp_file']} — skipping")

    ds_labels = [f"{config['dry_duration']}h"]
    for add_exp, add_cfg in additional_datasets:
        ds_labels.append(f"{add_cfg['dry_duration']}h")
    print(f"\nTotal datasets: {1 + len(additional_datasets)} ({' + '.join(ds_labels)})")

    output_dir = os.path.join(base_dir, f'Yinghui_Bootstrap_Calibration_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput: {output_dir}")

    model = HybridAnammoxModel(exp_data, config,
                                additional_datasets=additional_datasets if additional_datasets else None)
    wet_phases = model.setup_calibration(flow_data, config['inflow'], N_tanks=3)

    if not wet_phases:
        print("ERROR: No wet phases detected")
        return

    print(f"\nWet phases: {len(wet_phases)}")
    for i, wp in enumerate(wet_phases):
        print(f"  Phase {i+1}: {wp['start_time']:.1f} - {wp['end_time']:.1f} h")

    print(f"\n{'='*80}")
    print("BOOTSTRAP CALIBRATION (PRIMARY)")
    print(f"{'='*80}")

    n_boot = int(_safe_input("\nNumber of bootstrap iterations [100]: ", "100"))
    n_iter_s1 = int(_safe_input("Stage 1 MCMC iterations per bootstrap [8000]: ", "8000"))
    burnin_s1 = int(_safe_input("Stage 1 burnin per bootstrap [2000]: ", "2000"))
    n_iter_s2 = int(_safe_input("Stage 2 MCMC iterations per bootstrap [8000]: ", "8000"))
    burnin_s2 = int(_safe_input("Stage 2 burnin per bootstrap [2000]: ", "2000"))
    n_ens_boot = int(_safe_input("Ensemble samples per bootstrap iteration [100]: ", "100"))
    n_post_save = int(_safe_input("Posterior samples to save per iteration [50]: ", "50"))

    resample_choice = _safe_input("Resample method (replacement/split) [replacement]: ", "replacement")
    resample_method = 'replacement' if resample_choice.lower().startswith('r') else 'split'

    bootstrap_dir = os.path.join(output_dir, 'Bootstrap_Validation')
    bootstrap_result = run_bootstrap_validation(
        exp_data, config, flow_data,
        n_bootstrap=n_boot,
        cal_fraction=0.70,
        n_iter_s1=n_iter_s1, burnin_s1=burnin_s1,
        n_iter_s2=n_iter_s2, burnin_s2=burnin_s2,
        n_ensemble=n_ens_boot,
        output_dir=bootstrap_dir,
        resample_method=resample_method,
        n_posterior_samples_to_save=n_post_save,
        additional_datasets=additional_datasets if additional_datasets else None
    )

    if bootstrap_result is None or bootstrap_result['n_successful'] == 0:
        print("ERROR: Bootstrap calibration failed — no successful iterations")
        return

    print(f"\nBootstrap complete: "
          f"{bootstrap_result['n_successful']}/{bootstrap_result['n_bootstrap']} successful")

    print(f"\n{'='*80}")
    print("AGGREGATING BOOTSTRAP RESULTS")
    print(f"{'='*80}")

    success = aggregate_bootstrap_to_model(model, bootstrap_result)
    if not success:
        print("ERROR: Could not aggregate bootstrap results to model")
        return

    print(f"\n{'='*80}")
    print("GENERATING PLOTS (from aggregated bootstrap parameters)")
    print(f"{'='*80}")

    plot_parameter_posteriors(model, output_dir)
    plot_nh4_pathway_identifiability(model, output_dir)
    plot_literature_comparison(model, output_dir)

    plot_zone_rate_comparison_boxplot(model, output_dir)
    plot_zone_rate_summary(model, output_dir)

    generate_mcmc_posterior_plots(model, output_dir)

    plot_mcmc_uncertainty_timeseries(bootstrap_result, model, output_dir,
                                     n_draws=500)

    n_viz = int(_safe_input("Visualization ensemble samples [500]: ", "500"))
    viz_result = model.run_visualization_ensemble(n_samples=n_viz)

    print(f"\n{'='*80}")
    print("ENSEMBLE PREDICTIONS (from aggregated bootstrap parameters)")
    print(f"{'='*80}")

    n_ensemble = int(_safe_input("Ensemble samples for EMC prediction [200]: ", "200"))
    ensemble_result = model.run_ensemble_predictions(n_samples=n_ensemble)

    if ensemble_result is not None and ensemble_result['n_successful'] > 0:
        plot_calibration_fit(ensemble_result, exp_data, output_dir)
        plot_ensemble_boxplot_scatter(ensemble_result, exp_data, output_dir,
                                      dry_label='48h')
        save_calibration_report(model, ensemble_result, output_dir)

        results_per_ds = model.run_ensemble_predictions_per_dataset(n_samples=n_ensemble)
        if results_per_ds:
            plot_1to1_comparison_multi(results_per_ds, output_dir)
        else:
            plot_1to1_comparison(ensemble_result, exp_data, output_dir)
    else:
        print("WARNING: Ensemble predictions failed or no successful samples")

    print(f"\n{'='*80}")
    print("INDEPENDENT VALIDATION: 72hr DRY DURATION")
    print("(72hr was NOT used in calibration — true out-of-sample test)")
    print(f"{'='*80}")

    val_72_config = ANAMMOX_DATASET_CONFIG_72
    val_72_file = os.path.join(base_dir, val_72_config['exp_file'])
    val_72_exp = read_experimental_data_both_zones(val_72_file)

    if val_72_exp is not None:
        val_72_dir = os.path.join(output_dir, 'Independent_Validation_72hr')
        os.makedirs(val_72_dir, exist_ok=True)

        prediction_inflow_72 = val_72_config['inflow'].copy()

        n_val_samples = int(_safe_input(
            "72hr validation ensemble samples [200]: ", "200"))

        val_72_result = run_prediction_simulation(
            model, prediction_inflow_72, flow_data,
            dry_duration=72.0, config=config,
            n_samples=n_val_samples, max_spinup_cycles=10
        )

        if val_72_result and val_72_result['n_successful'] > 0:
            print(f"\n72hr prediction: {val_72_result['n_successful']}/{n_val_samples} successful")

            print(f"\n{'─'*60}")
            print(f"{'Species':<12} {'Zone':<6} {'Observed':<12} {'Predicted':<12} {'Error%':<10}")
            print(f"{'─'*60}")

            val_72_rows = []
            for zone, zone_short in [('unsaturated', 'USZ'), ('saturated', 'SZ')]:
                for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                    obs_val = val_72_exp['averages'][zone][sp]
                    pred_vals = val_72_result['emc_predictions'][zone][sp]
                    if pred_vals:
                        pred_mean = np.mean(pred_vals)
                        pred_lo = np.percentile(pred_vals, 2.5)
                        pred_hi = np.percentile(pred_vals, 97.5)
                        error_pct = 100 * abs(pred_mean - obs_val) / max(obs_val, 0.001)
                        rmse = np.sqrt(np.mean([(p - obs_val)**2 for p in pred_vals]))
                        print(f"  {sp:<10} {zone_short:<6} {obs_val:<12.3f} "
                              f"{pred_mean:<12.3f} {error_pct:<10.1f}")
                        val_72_rows.append({
                            'zone': zone_short, 'species': sp,
                            'observed_mean': obs_val,
                            'predicted_mean': pred_mean,
                            'predicted_ci_low': pred_lo,
                            'predicted_ci_high': pred_hi,
                            'error_pct': error_pct,
                            'RMSE': rmse
                        })
            print(f"{'─'*60}")

            if val_72_rows:
                pd.DataFrame(val_72_rows).to_csv(
                    os.path.join(val_72_dir, 'independent_validation_72hr.csv'),
                    index=False)
                print(f"\nSaved: {val_72_dir}/independent_validation_72hr.csv")

            scatter_rows = []
            for zone, zone_short in [('unsaturated', 'USZ'), ('saturated', 'SZ')]:
                for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                    pred_vals = val_72_result['emc_predictions'][zone][sp]
                    if pred_vals:
                        pred_mean = np.mean(pred_vals)
                        pred_lo = np.percentile(pred_vals, 2.5)
                        pred_hi = np.percentile(pred_vals, 97.5)
                        for dp in val_72_exp['raw_data']:
                            obs_val = dp[zone][sp]
                            scatter_rows.append({
                                'hrt_dataset': '72hr',
                                'cal_val': 'independent_validation',
                                'zone': zone_short,
                                'species': sp,
                                'observed': obs_val,
                                'predicted_mean': pred_mean,
                                'predicted_ci_low': pred_lo,
                                'predicted_ci_high': pred_hi
                            })
            if scatter_rows:
                pd.DataFrame(scatter_rows).to_csv(
                    os.path.join(val_72_dir,
                                 'independent_validation_72hr_scatter.csv'),
                    index=False)
                print(f"Saved: independent_validation_72hr_scatter.csv")
        else:
            print("WARNING: 72hr prediction failed")
    else:
        print(f"WARNING: Could not load {val_72_config['exp_file']} — skipping 72hr validation")

    model.run_consistency_check()

    run_sa = _safe_input("\nRun sensitivity analysis? (yes/no) [default: yes]: ", "yes")
    if run_sa.lower() in ['yes', 'y']:
        print("\nSensitivity analysis methods:")
        print("  1. OAT  — fast local one-at-a-time (~30 evaluations)")
        print("  2. Morris — global screening (~300 evaluations)")
        print("  3. Sobol — full variance-based global (~4000+ evaluations)")

        run_oat_flag = _safe_input("  Run OAT? (yes/no) [default: yes]: ", "yes").lower() in ['yes', 'y']
        run_morris_flag = _safe_input("  Run Morris? (yes/no) [default: yes]: ", "yes").lower() in ['yes', 'y']
        run_sobol_flag = _safe_input("  Run Sobol? (yes/no) [default: yes]: ", "yes").lower() in ['yes', 'y']

        morris_traj = 20
        sobol_n_base = 128
        if run_morris_flag:
            morris_traj = int(_safe_input("  Morris trajectories [20]: ", "20"))
        if run_sobol_flag:
            sobol_n_base = int(_safe_input("  Sobol base sample size [128]: ", "128"))

        sa_results = run_full_sensitivity_analysis(
            model, output_dir,
            oat=run_oat_flag, morris=run_morris_flag, sobol=run_sobol_flag,
            morris_trajectories=morris_traj, sobol_n=sobol_n_base
        )

    print("\n" + "=" * 80)
    print("BOOTSTRAP-PRIMARY CALIBRATION COMPLETE")
    print("=" * 80)
    print(f"\nOutput: {output_dir}/")
    print(f"\nBootstrap: {bootstrap_result['n_successful']}/{n_boot} successful iterations")
    print(f"Resample method: {resample_method}")

    if ensemble_result and ensemble_result['n_successful'] > 0:
        print(f"Ensemble predictions: {ensemble_result['n_successful']}/{n_ensemble}")

        total_error = []
        for zone in ['unsaturated', 'saturated']:
            for sp in ['NH4_N', 'NO2_N', 'NO3_N']:
                exp_val = exp_data['averages'][zone][sp]
                model_vals = ensemble_result['emc_samples'][zone][sp]
                if model_vals:
                    error = 100 * abs(np.mean(model_vals) - exp_val) / max(exp_val, 0.001)
                    total_error.append(error)

        if total_error:
            print(f"\nCalibration fit error: {np.mean(total_error):.1f}% (mean across all species)")

    combined = model.get_combined_params()
    if combined is not None:
        print(f"\n--- FINAL 10 PARAMETERS (median across bootstrap iterations) ---")
        for i, name in enumerate(model.ALL_PARAM_NAMES):
            print(f"  {name}: {combined[i]:.4f}")

    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    run_prediction_mode(model, flow_data, config, output_dir)

if __name__ == "__main__":
    main()
