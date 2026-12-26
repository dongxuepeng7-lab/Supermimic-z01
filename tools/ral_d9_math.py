"""Session-cross-fitted horizon choices with comparative, not merely absolute, validation."""
import numpy as np
from ral_dv2_math import session_weights


def fit_model(data, mask, ridge, cfg):
    x = np.asarray(data['features'], dtype=float)[mask]
    y = np.clip(np.asarray(data['risk'], dtype=float)[mask], 0, cfg['risk_fit_cap'])
    sessions = np.asarray(data['session_id'])[mask]
    if len(x) < 32 or len(set(sessions)) < 3:
        raise ValueError('insufficient_fit_support')
    w = session_weights(sessions)
    fixed = int((w @ y).argmin())
    mean = w @ x
    scale = np.sqrt(w @ ((x - mean)**2)).clip(.01)
    z = np.clip((x - mean) / scale, -5, 5)
    design = np.column_stack((np.ones(len(x)), z))
    # Pairwise risk differences target the actual decision; no quadratic features.
    target = y - y[:, fixed, None]
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0
    coef = np.linalg.solve(design.T @ (w[:, None] * design) + penalty,
                           design.T @ (w[:, None] * target))
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                baseline_index=fixed, ridge=ridge, fit_sessions=sorted(set(sessions.tolist())))


def choose(model, features, margin):
    z = np.clip((np.asarray(features) - model['mean']) / model['scale'], -5, 5)
    delta = np.column_stack((np.ones(len(z)), z)) @ np.asarray(model['coef'])
    idx = delta.argmin(1)
    # Insufficient predicted advantage means fixed-horizon fallback at this state.
    idx[delta[np.arange(len(idx)), idx] > -margin] = model['baseline_index']
    return idx


def crossfit(data, ridge, cfg):
    sessions = np.asarray(data['session_id'])
    valid = np.asarray(data['eligible'], dtype=bool)
    choice = np.zeros(len(sessions), dtype=int)
    folds = []
    for session in sorted(set(sessions.tolist())):
        train = valid & (sessions != session)
        model = fit_model(data, train, ridge, cfg)
        holdout = sessions == session
        choice[holdout] = choose(model, data['features'][holdout], cfg['prediction_margin'])
        folds.append(dict(held_out=session, train_sessions=model['fit_sessions'],
                          baseline_index=model['baseline_index']))
    return choice, folds


def audit(data, indices, mask, cfg):
    risk = np.asarray(data['risk'], dtype=float)
    mask = np.asarray(mask, dtype=bool)
    sessions = np.asarray(data['session_id'])
    rows = []
    for session in sorted(set(sessions.tolist())):
        all_rows = sessions == session
        valid = all_rows & mask
        rows.append(dict(session=session, total=int(all_rows.sum()), valid=int(valid.sum()),
                         coverage=float(valid.sum() / all_rows.sum())))
    supported = [r['session'] for r in rows if r['valid'] >= cfg['min_cal_blocks_per_session']]
    good = mask & np.isin(sessions, supported)
    if not good.any():
        return dict(coverage=float(np.mean([r['coverage'] for r in rows])), supported_sessions=0,
                    selected_risk=None, fixed_risks=None, best_fixed_risk=None,
                    expected_permutation_risk=None, sign_agreement=None, rows=rows)
    w = session_weights(sessions[good])
    idx = np.asarray(indices)[good]
    rr = risk[good]
    histogram = np.bincount(idx, minlength=risk.shape[1]) / len(idx)
    fixed = w @ rr
    return dict(coverage=float(np.mean([r['coverage'] for r in rows])), supported_sessions=len(supported),
                selected_risk=float(w @ rr[np.arange(len(idx)), idx]),
                fixed_risks=fixed.tolist(), best_fixed_risk=float(fixed.min()),
                expected_permutation_risk=float(w @ (rr @ histogram)),
                sign_agreement=float(w @ data['direction_agreement'][good][np.arange(len(idx)), idx]),
                histogram=histogram.tolist(), rows=rows,
                weighting='equal supported sessions; >=3 quality-valid blocks/session; permutation expectation over same scoring rows')


def comparative_reasons(report, cfg, prefix):
    reasons = []
    if report['supported_sessions'] < cfg['min_cal_sessions']:
        reasons.append(prefix + '_insufficient_sessions')
    if report['coverage'] < cfg['min_cal_coverage']:
        reasons.append(prefix + '_insufficient_coverage')
    risk = report['selected_risk']
    if risk is None or risk > cfg['max_cal_relative_error']:
        reasons.append(prefix + '_absolute_error')
    agreement = report['sign_agreement']
    if agreement is None or agreement < cfg['min_cal_sign_agreement']:
        reasons.append(prefix + '_sign_agreement')
    for field, name in [('best_fixed_risk', 'fixed'), ('expected_permutation_risk', 'permutation')]:
        control = report[field]
        if risk is None or control is None or not risk < control * (1 - cfg['min_relative_gain']):
            reasons.append(prefix + '_no_gain_over_' + name)
    return reasons


def select(fit, cal, cfg, horizons):
    if set(fit['session_id']) & set(cal['session_id']):
        raise ValueError('Fit/cal session leakage')
    eligible = np.asarray(fit['eligible'], dtype=bool)
    if eligible.sum() < cfg['min_fit_rows'] or len(set(fit['session_id'][eligible])) < cfg['min_fit_sessions']:
        return dict(status='blocked_insufficient_fit', reasons=['insufficient_fit_support']), None
    candidates = []
    for ridge in cfg['ridges']:
        try:
            choice, folds = crossfit(fit, ridge, cfg)
        except ValueError as error:
            if str(error) != 'insufficient_fit_support':
                raise
            return dict(status='blocked_insufficient_fit', reasons=['insufficient_leave_session_out_support']), None
        report = audit(fit, choice, eligible, cfg)
        candidates.append((report['selected_risk'], -ridge, choice, folds, report))
    # Independent cal never selects a hyperparameter. Ties favor stronger shrinkage.
    _, negative_ridge, choice, folds, oof = min(candidates, key=lambda x: (float('inf') if x[0] is None else x[0], x[1]))
    ridge = -negative_ridge
    model = fit_model(fit, eligible, ridge, cfg)
    cal_choice = choose(model, cal['features'], cfg['prediction_margin'])
    validation = audit(cal, cal_choice, cal['eligible'], cfg)
    reasons = comparative_reasons(oof, cfg, 'fit_oof') + comparative_reasons(validation, cfg, 'cal')
    counts = {str(h): int(((choice == i) & eligible).sum()) for i, h in enumerate(horizons)}
    if sum(v >= cfg['min_horizon_blocks'] for v in counts.values()) < 2:
        reasons.append('degenerate_fit_assignment')
    report = dict(status='ready' if not reasons else 'fallback_fixed', reasons=reasons,
                  model=model, chosen_ridge=ridge, fit_oof=oof, calibration=validation,
                  fit_rows=len(eligible), fit_eligible=int(eligible.sum()), fit_histogram=counts,
                  fallback_horizon=horizons[model['baseline_index']], folds=folds,
                  candidate_oof_risks=[dict(ridge=-r[1], selected_risk=r[0]) for r in candidates],
                  original_certified_D=False, formal_results=False, cal_used_for_hyperparameters=False,
                  selection_scope='OOF choices on policy fit states; all-fit model on disjoint cal sessions; empirical finite-direction validation only')
    return report, dict(horizons=np.asarray(horizons)[choice], accepted=eligible,
                        cal_horizons=np.asarray(horizons)[cal_choice])
