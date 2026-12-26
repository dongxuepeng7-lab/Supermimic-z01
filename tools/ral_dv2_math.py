"""CPU-only, testable selection rules for the D_v2 development experiment."""
import numpy as np


def derivative_labels(returns, eps, model_derivatives, terminated, cfg):
    """returns[B,D,3,2]: small +/-; repeated small +/-; large +/-."""
    r = np.asarray(returns, dtype=np.float64)
    small = (r[:, :, 0, 0] - r[:, :, 0, 1]) / (2 * eps[0])
    repeat = (r[:, :, 1, 0] - r[:, :, 1, 1]) / (2 * eps[0])
    large = (r[:, :, 2, 0] - r[:, :, 2, 1]) / (2 * eps[1])
    noise = np.abs(small - repeat)
    signal = np.abs((small + repeat) / 2)
    finite = np.isfinite(r).all((2, 3)) & np.isfinite(model_derivatives).all(-1)
    valid = finite & (signal >= cfg['derivative_floor'])
    valid &= noise <= cfg['max_noise_fraction'] * signal
    valid &= np.abs(large - (small + repeat) / 2) <= cfg['max_scale_disagreement'] * np.maximum(signal, cfg['derivative_floor'])
    valid &= ~np.asarray(terminated, dtype=bool)[:, None]
    target = (small + repeat) / 2
    error = np.abs(model_derivatives - target[:, :, None]) / np.maximum(signal[:, :, None], cfg['derivative_floor'])
    agrees = model_derivatives * target[:, :, None] > 0
    count = valid.sum(1)
    # Invalid measurements are retained in quality counts and excluded from fitting,
    # never replaced by a successful zero derivative.
    risk = np.where(valid[:, :, None], error, 0).sum(1) / np.maximum(count[:, None], 1)
    agreement = np.where(valid[:, :, None], agrees, 0).sum(1) / np.maximum(count[:, None], 1)
    return dict(reference_derivative=target, repeat_noise=noise, direction_valid=valid,
                valid_directions=count, eligible=count >= cfg['min_valid_directions'],
                risk=risk, direction_agreement=agreement)


def session_weights(sessions):
    sessions = np.asarray(sessions)
    unique, inverse, counts = np.unique(sessions, return_inverse=True, return_counts=True)
    return 1 / (len(unique) * counts[inverse])


def fit_ridge(features, risk, eligible, sessions, ridge):
    x = np.asarray(features, dtype=np.float64)[eligible]
    y = np.log1p(np.clip(np.asarray(risk)[eligible], 0, 20))
    if len(x) < 32 or len(set(np.asarray(sessions)[eligible])) < 3:
        raise ValueError('Insufficient independent fit support for selector')
    w = session_weights(np.asarray(sessions)[eligible])
    mean = np.sum(w[:, None] * x, 0)
    scale = np.sqrt(np.sum(w[:, None] * (x - mean) ** 2, 0)).clip(.01)
    z = np.clip((x - mean) / scale, -5, 5)
    design = np.concatenate((np.ones((len(z), 1)), z, z * z), 1)
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0
    coef = np.linalg.solve(design.T @ (w[:, None] * design) + penalty, design.T @ (w[:, None] * y))
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                ridge=ridge, fit_blocks=len(x), fit_sessions=len(set(np.asarray(sessions)[eligible])))


def predict_risk(model, features):
    z = np.clip((np.asarray(features) - model['mean']) / model['scale'], -5, 5)
    design = np.concatenate((np.ones((len(z), 1)), z, z * z), 1)
    return np.expm1(np.clip(design @ np.asarray(model['coef']), 0, np.log(21)))


def assign_horizons(model, features, cfg):
    risk = predict_risk(model, features)
    chosen = risk.argmin(1)  # horizons are sorted; exact ties favor shorter H.
    accepted = risk[np.arange(len(risk)), chosen] <= cfg['max_predicted_relative_error']
    return np.asarray(cfg['horizons'])[chosen], accepted, risk


def calibrate_selector(model, data, cfg):
    h, accepted, predicted = assign_horizons(model, data['features'], cfg)
    chosen = np.searchsorted(cfg['horizons'], h)
    # Label-quality failures stay in the coverage denominator.
    usable = accepted & data['eligible']
    selected = data['risk'][np.arange(len(h)), chosen]
    agreement = data['direction_agreement'][np.arange(len(h)), chosen]
    rows = []
    for session in sorted(set(data['session_id'].astype(str))):
        mask = data['session_id'].astype(str) == session
        good = usable & mask
        rows.append(dict(session=session, blocks=int(mask.sum()), usable=int(good.sum()),
                         coverage=float(good.sum() / mask.sum()),
                         risk=float(selected[good].mean()) if good.any() else None,
                         agreement=float(agreement[good].mean()) if good.any() else None))
    supported = [r for r in rows if r['usable'] >= cfg['min_cal_blocks_per_session']]
    coverage = float(np.mean([r['coverage'] for r in rows]))
    mean_risk = float(np.mean([r['risk'] for r in supported])) if supported else None
    mean_agreement = float(np.mean([r['agreement'] for r in supported])) if supported else None
    histogram = {str(v): int(((h == v) & usable).sum()) for v in cfg['horizons']}
    reasons = []
    if len(supported) < cfg['min_cal_sessions']: reasons.append('insufficient_cal_sessions')
    if coverage < cfg['min_cal_coverage']: reasons.append('insufficient_cal_coverage')
    if mean_risk is None or mean_risk > cfg['max_cal_relative_error']: reasons.append('cal_gradient_error')
    if mean_agreement is None or mean_agreement < cfg['min_cal_sign_agreement']: reasons.append('cal_direction_agreement')
    return dict(passed=not reasons, reasons=reasons, coverage=coverage,
                mean_relative_error=mean_risk, mean_sign_agreement=mean_agreement,
                supported_sessions=len(supported), rows=rows, histogram=histogram,
                empirical_only=True, certified_policy_return_bound=False)


def permute_eligible(horizons, accepted, rng):
    result = np.asarray(horizons).copy()
    ids = np.flatnonzero(accepted)
    result[ids] = result[ids][rng.permutation(len(ids))]
    return result
