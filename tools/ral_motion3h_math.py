"""Fit-only motion descriptors -> BPTT horizons; no policy ensemble or outcome lookup."""
import numpy as np

FEATURES = ['duration_s', 'joint_speed_rms', 'joint_speed_p95', 'joint_acceleration_rms',
            'root_speed_mean', 'root_speed_p95', 'vertical_speed_rms', 'height_mean',
            'height_std', 'joint_range_mean']


def descriptor(path):
    with np.load(path, allow_pickle=False) as z:
        fps = float(z['fps'].reshape(-1)[0])
        q, p = z['joint_pos'].astype(float), z['body_pos_w'][:, 0].astype(float)
    if fps <= 0 or len(q) < 3 or not np.isfinite(q).all() or not np.isfinite(p).all():
        raise ValueError('Invalid reference motion')
    qd = np.gradient(q, 1 / fps, axis=0)
    qdd = np.gradient(qd, 1 / fps, axis=0)
    v = np.gradient(p, 1 / fps, axis=0)
    speed = np.linalg.norm(v, axis=1)
    return np.array([(len(q)-1)/fps, np.sqrt(np.mean(qd**2)), np.quantile(np.abs(qd), .95),
                     np.sqrt(np.mean(qdd**2)), speed.mean(), np.quantile(speed, .95),
                     np.sqrt(np.mean(v[:, 2]**2)), p[:, 2].mean(), p[:, 2].std(),
                     np.ptp(q, axis=0).mean()])


def fit_tree(x, completion, progress, sessions, cfg, depth=0):
    """A depth-limited policy tree; completion first, valid-duration fraction breaks ties."""
    x, y, p, sessions = map(np.asarray, (x, completion, progress, sessions))
    if len(x) < cfg['min_leaf_clips'] or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Insufficient/nonfinite selector data')
    means, secondary = y.mean(0), p.mean(0)
    best = max(range(y.shape[1]), key=lambda i: (means[i], secondary[i], -i))
    node = dict(horizon_index=best, clips=len(x), sessions=sorted(set(sessions.tolist())),
                completion_means=means.tolist(), progress_means=secondary.tolist())
    if depth >= cfg['max_depth']:
        return node
    candidate = None
    for j in range(x.shape[1]):
        for threshold in np.unique(np.quantile(x[:, j], cfg['split_quantiles'])):
            left = x[:, j] <= threshold
            if any(mask.sum() < cfg['min_leaf_clips'] or len(set(sessions[mask])) < cfg['min_leaf_sessions'] for mask in (left, ~left)):
                continue
            children, score, tie = [], 0., 0.
            for mask in (left, ~left):
                ym, pm = y[mask].mean(0), p[mask].mean(0)
                h = max(range(y.shape[1]), key=lambda i: (ym[i], pm[i], -i))
                score += mask.mean() * ym[h]
                tie += mask.mean() * pm[h]
                children.append(h)
            # No forced diversity or progress-only split on an all-success set.
            if children[0] == children[1] or score < means[best] + cfg['min_split_gain']:
                continue
            key = (score, tie, -j, -float(threshold))
            if candidate is None or key > candidate[0]:
                candidate = (key, j, float(threshold), left)
    if candidate is not None:
        _, j, threshold, left = candidate
        node.update(feature=j, feature_name=FEATURES[j], threshold=threshold,
                    left=fit_tree(x[left], y[left], p[left], sessions[left], cfg, depth+1),
                    right=fit_tree(x[~left], y[~left], p[~left], sessions[~left], cfg, depth+1))
    return node


def predict(tree, x):
    def one(row, node):
        if 'feature' not in node:
            return node['horizon_index']
        return one(row, node['left'] if row[node['feature']] <= node['threshold'] else node['right'])
    return np.array([one(row, tree) for row in np.asarray(x)], dtype=int)


def crossfit(x, completion, progress, sessions, cfg):
    sessions = np.asarray(sessions)
    choices = np.zeros(len(x), dtype=int)
    folds = []
    for session in sorted(set(sessions.tolist())):
        train = sessions != session
        model = fit_tree(x[train], completion[train], progress[train], sessions[train], cfg)
        choices[~train] = predict(model, x[~train])
        folds.append(dict(held_out=session, training_sessions=sorted(set(sessions[train].tolist())), tree=model))
    return choices, folds


def fit_outcomes(evaluations, names, horizons, scenarios):
    """Only whitelisted fit clip outcomes reach the selector, even if files include all clips."""
    wanted = set(names)
    y, p = np.zeros((len(names), len(horizons))), np.zeros((len(names), len(horizons)))
    for hi, h in enumerate(horizons):
        for scenario in scenarios:
            rows = {e['motion_id']: e for e in evaluations[(h, scenario)]['episodes'] if e['motion_id'] in wanted}
            if set(rows) != wanted:
                raise ValueError('Incomplete fit-only scout outcomes')
            for i, name in enumerate(names):
                e = rows[name]
                y[i, hi] += float(e['complete']) / len(scenarios)
                p[i, hi] += min(1., e['valid_s']/e['planned_s']) / len(scenarios)
    return y, p
