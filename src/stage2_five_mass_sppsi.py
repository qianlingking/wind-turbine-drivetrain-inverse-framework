"""Five-mass SPPSI. Numerical functions extracted unchanged from sealed solver.
J/C fixed; K supplied by Stage I and design mapping. No aerodynamic mean.
"""
from pathlib import Path
from types import SimpleNamespace
import json,time,argparse
import numpy as np,pandas as pd
from scipy.linalg import expm
SCALE=np.r_[np.full(4,1.),np.full(5,10.),1.e8]
WINDOW_SECONDS=12.
SIGMA_OMEGA=float(np.sqrt(1.e-7))
def fill_visible_for_prior(x: np.ndarray) -> np.ndarray:
    """Only a preprocessing value for priors/initialisation; masked samples stay masked in likelihood."""
    x = np.asarray(x, float).copy()
    good = np.isfinite(x)
    if good.sum() == 0:
        raise ValueError("An entire required channel is absent")
    if not good.all():
        x[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), x[good])
    return x

def transition_matrices(engine, K: np.ndarray, C: np.ndarray, dt: float):
    """Match the archived exact-FOH dynamics used by build_affine_system."""
    A = np.zeros((9, 9), dtype=float)
    A[:4, 4:] = np.column_stack([np.eye(4), np.zeros(4)]) - np.column_stack([np.zeros(4), np.eye(4)])
    for i in range(4):
        A[4+i, i] -= K[i] / engine.J[i]
        A[5+i, i] += K[i] / engine.J[i+1]
        A[4+i, 4+i] -= C[i] / engine.J[i]
        A[4+i, 5+i] += C[i] / engine.J[i]
        A[5+i, 4+i] += C[i] / engine.J[i+1]
        A[5+i, 5+i] -= C[i] / engine.J[i+1]
    B = np.zeros((9, 2), dtype=float)
    B[4, 0] = 1.0 / engine.J[0]
    B[8, 1] = -1.0 / engine.J[-1]
    aug = np.zeros((13, 13), dtype=float)
    aug[:9, :9], aug[:9, 9:11], aug[9:11, 11:] = A, B, np.eye(2)
    E = expm(aug * dt)
    F, G, H = E[:9, :9], E[:9, 9:11], E[:9, 11:] / dt
    # q=[physical state(9), Ta]. Eta is the Ta random-walk increment;
    # x_next = F*x + G_a*Ta + H_a*eta + forcing, Ta_next=Ta+eta.
    M = np.zeros((10, 10), dtype=float)
    M[:9, :9] = F
    M[:9, 9] = G[:, 0]
    M[9, 9] = 1.0
    b = np.r_[H[:, 0], 1.0]
    input_left = G[:, 1] - H[:, 1]
    input_right = H[:, 1]
    return M, b, input_left, input_right

def initial_prior(engine, d: pd.DataFrame, K: np.ndarray):
    om1 = d.omega1_obs_rad_s.to_numpy(float)
    om5 = d.omega5_obs_rad_s.to_numpy(float)
    om1 = engine.fill_visible_for_prior(om1 if np.isfinite(om1).any() else om5)
    om5 = engine.fill_visible_for_prior(om5 if np.isfinite(om5).any() else om1)
    tg = engine.fill_visible_for_prior(d.Tg_lss_Nm.to_numpy(float))
    mean = np.r_[tg[0] / K, np.linspace(om1[0], om5[0], 5), 0.0]
    sd_delta = 0.5 * max(abs(tg[0]), 1.0e6) / K
    sd = np.r_[sd_delta, np.full(5, 0.01), 1.0e6]
    return mean / SCALE, np.diag((sd / SCALE) ** 2)

def filter_smooth_window(engine, d: pd.DataFrame, K: np.ndarray, C: np.ndarray,
                         sigma: float, mean0: np.ndarray, cov0: np.ndarray,
                         q_scale: float = 1.0):
    """Filter and locally RTS-smooth one chunk; return its terminal filtered posterior."""
    t = d.time_s.to_numpy(float)
    n = len(t)
    dt = float(np.median(np.diff(t)))
    if n < 2 or not np.allclose(np.diff(t), dt, atol=1e-9):
        raise ValueError("Each 12-s chunk must lie on a uniform sampling grid")

    omega1_raw = d.omega1_obs_rad_s.to_numpy(float)
    omega5_raw = d.omega5_obs_rad_s.to_numpy(float)
    # Filled channels are only used by diagnostics; real measurement updates
    # below always retain the original NaNs.
    if np.isfinite(omega1_raw).any():
        omega1 = engine.fill_visible_for_prior(omega1_raw)
    elif np.isfinite(omega5_raw).any():
        omega1 = engine.fill_visible_for_prior(omega5_raw)
    else:
        omega1 = np.zeros(n)
    if np.isfinite(omega5_raw).any():
        omega5 = engine.fill_visible_for_prior(omega5_raw)
    elif np.isfinite(omega1_raw).any():
        omega5 = engine.fill_visible_for_prior(omega1_raw)
    else:
        omega5 = np.zeros(n)
    tg = engine.fill_visible_for_prior(d.Tg_lss_Nm.to_numpy(float))

    M, b, in_left, in_right = engine.transition_matrices(engine, K, C, dt)
    # Same scaling, exact-FOH transition, and Ta random-walk covariance as the
    # full-record model. The 1e5-Nm increment SD is retained unchanged.
    S = np.diag(SCALE)
    invS = np.diag(1.0 / SCALE)
    Ms = invS @ M @ S
    bs = invS @ b
    if not np.isfinite(q_scale) or q_scale <= 0:
        raise ValueError("q_scale must be positive and finite")
    Q = (1.0e5 ** 2) * float(q_scale) * np.outer(bs, bs)
    Hobs = np.zeros((2, 10), dtype=float)
    Hobs[0, 4] = 1.0
    Hobs[1, 8] = 1.0
    Hs = Hobs @ S
    R = float(sigma) ** 2
    obs = np.column_stack([omega1_raw, omega5_raw])

    mp = np.empty((n, 10))
    Pp = np.empty((n, 10, 10))
    mf = np.empty((n, 10))
    Pf = np.empty((n, 10, 10))
    m, P = mean0.copy(), cov0.copy()
    observed_scalars = 0
    for k in range(n):
        if k > 0:
            u = (in_left * tg[k - 1] + in_right * tg[k]) / SCALE[:9]
            m = Ms @ m + np.r_[u, 0.0]
            P = Ms @ P @ Ms.T + Q
        mp[k], Pp[k] = m, P
        keep = np.isfinite(obs[k])
        if keep.any():
            Hk = Hs[keep]
            innovation = obs[k, keep] - Hk @ m
            V = Hk @ P @ Hk.T + np.eye(int(keep.sum())) * R
            gain = np.linalg.solve(V, Hk @ P).T
            m = m + gain @ innovation
            I_KH = np.eye(10) - gain @ Hk
            P = I_KH @ P @ I_KH.T + gain @ (np.eye(int(keep.sum())) * R) @ gain.T
            P = 0.5 * (P + P.T)
            observed_scalars += int(keep.sum())
        mf[k], Pf[k] = m, P

    # Backward pass is restricted to this window. At its final sample the
    # smoothed and filtered posteriors coincide, so this posterior is safe to
    # carry forward without leaking data from a future window.
    ms = mf.copy()
    for k in range(n - 2, -1, -1):
        cross = Pf[k] @ Ms.T
        gain = cross @ np.linalg.pinv(Pp[k + 1], rcond=1e-12, hermitian=True)
        ms[k] = mf[k] + gain @ (ms[k + 1] - mp[k + 1])

    q = ms * SCALE
    state = q[:, :9]
    omega = state[:, 4:]
    v = omega[:, :4] - omega[:, 1:]
    delta = state[:, :4]
    ta = q[:, 9]
    pred = {"omega": omega, "v": v, "delta": delta, "Ta": ta,
            "Ts": delta * K + v * C}
    diag = {"sample_count": n, "observed_speed_scalars": observed_scalars,
            "dt_s": dt, "local_backward_smoothing": True}
    terminal_mean = mf[-1].copy()
    terminal_cov = Pf[-1].copy()
    return pred, terminal_mean, terminal_cov, (tg, in_left, in_right, Ms, Q), diag

def propagate_posterior_to_next_sample(mean: np.ndarray, cov: np.ndarray,
                                       tg_left: float, tg_right: float,
                                       in_left: np.ndarray, in_right: np.ndarray,
                                       Ms: np.ndarray, Q: np.ndarray):
    """Predict the previous window's terminal filtered posterior to next t0."""
    u = (in_left * tg_left + in_right * tg_right) / SCALE[:9]
    next_mean = Ms @ mean + np.r_[u, 0.0]
    next_cov = Ms @ cov @ Ms.T + Q
    return next_mean, 0.5 * (next_cov + next_cov.T)

def window_indices(t: np.ndarray, duration: float, count: int):
    start = float(t[0])
    for wi in range(count):
        lo = start + WINDOW_SECONDS * wi
        hi = min(start + WINDOW_SECONDS * (wi + 1), duration + start)
        if wi < count - 1:
            mask = (t >= lo - 1e-9) & (t < hi - 1e-9)
        else:
            mask = (t >= lo - 1e-9) & (t <= hi + 1e-9)
        yield wi, lo, hi, mask

def fit_rolling(roll, engine, obs: pd.DataFrame, K: np.ndarray, C: np.ndarray,
                sigma: float, q_scale: float = 1.0):
    t = obs.time_s.to_numpy(float)
    dt = float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t), dt, atol=1e-8):
        raise ValueError("Rolling-window inference requires uniform time samples")
    duration = float(t[-1] - t[0])
    nwin = int(round(duration / WINDOW_SECONDS))
    if nwin < 1 or not np.isclose(nwin * WINDOW_SECONDS, duration, atol=dt + 1e-8):
        raise ValueError(f"Record duration {duration:g}s is not compatible with 12-s windows")

    # Build only the t0 Gaussian mean from visible channels. Passing the full
    # known-input record lets the helper extrapolate a short leading Tg gap
    # caused by a signed timing offset; it does not enter any likelihood update.
    mean, cov = roll.initial_prior(engine, obs, K)
    pred_parts = {name: [] for name in ("omega", "v", "delta", "Ta", "Ts")}
    carry_rows = []
    previous_tg = None
    previous_transition = None
    started = time.perf_counter()
    for wi, lo, hi, mask in window_indices(t, duration, nwin):
        wd = obs.loc[mask].reset_index(drop=True)
        if len(wd) < 2:
            raise ValueError(f"Window W{wi+1:02d} has fewer than two samples")
        if wi:
            tg_now = engine.fill_visible_for_prior(wd.Tg_lss_Nm.to_numpy(float))
            mean, cov = roll.propagate_posterior_to_next_sample(
                mean, cov, previous_tg, float(tg_now[0]),
                *previous_transition)
        pred, terminal_mean, terminal_cov, transition, diag = roll.filter_smooth_window(
            engine, wd, K, C, sigma, mean, cov, q_scale=q_scale)
        for name in pred_parts:
            pred_parts[name].append(pred[name])
        carry_rows.append({
            "window": f"W{wi+1:02d}", "start_s": lo, "end_s": hi,
            "sample_count": int(len(wd)),
            "prior_mean_scaled": json.dumps(mean.tolist()),
            "prior_cov_trace_scaled": float(np.trace(cov)),
            "terminal_filtered_mean_scaled": json.dumps(terminal_mean.tolist()),
            "terminal_filtered_cov_trace_scaled": float(np.trace(terminal_cov)),
            "local_backward_smoothing": True,
        })
        if wi < nwin - 1:
            tg_window = engine.fill_visible_for_prior(wd.Tg_lss_Nm.to_numpy(float))
            previous_tg = float(tg_window[-1])
            previous_transition = transition[1:]
        mean, cov = terminal_mean, terminal_cov
    result = {name: np.concatenate(parts, axis=0) for name, parts in pred_parts.items()}
    if any(len(result[name]) != len(obs) for name in result):
        raise RuntimeError("Concatenated rolling prediction length differs from the input record")
    return result, carry_rows, nwin, time.perf_counter() - started

def reconstruct(observations,J,K,C,sigma=SIGMA_OMEGA,q_scale=1.):
 if any('true' in name.lower() for name in observations.columns):raise ValueError('Truth fields are not fit inputs')
 engine=SimpleNamespace(J=np.asarray(J),transition_matrices=transition_matrices,fill_visible_for_prior=fill_visible_for_prior)
 roll=SimpleNamespace(initial_prior=initial_prior,filter_smooth_window=filter_smooth_window,propagate_posterior_to_next_sample=propagate_posterior_to_next_sample)
 return fit_rolling(roll,engine,observations,np.asarray(K),np.asarray(C),sigma,q_scale=q_scale)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--parameters',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--sigma',type=float,default=SIGMA_OMEGA);p.add_argument('--q-scale',type=float,default=1.);a=p.parse_args()
 par=json.loads(a.parameters.read_text());obs=pd.DataFrame(dict(np.load(a.input))) if a.input.suffix=='.npz' else pd.read_csv(a.input);a.output.mkdir(parents=True,exist_ok=True);pred,carry,nwin,runtime=reconstruct(obs,par['J'],par['K'],par['C'],a.sigma,a.q_scale);np.savez_compressed(a.output/'prediction.npz',time=obs.time_s.to_numpy(),**pred);pd.DataFrame(carry).to_csv(a.output/'posterior_carry.csv',index=False);(a.output/'fit_seal.json').write_text(json.dumps({'J':par['J'],'K':par['K'],'C':par['C'],'sigma':a.sigma,'q_scale':a.q_scale,'n_windows':nwin,'runtime':runtime,'reference_used_for_fit':False},indent=2))
