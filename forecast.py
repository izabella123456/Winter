"""Прогноз продаж по SKU. python forecast.py [--validate] [--demo]"""

import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent
train, test, sample = [
    pd.read_csv(ROOT / "data" / f"{name}.csv") for name in ("train", "test", "sample_submission")
]
months = train.columns[2:]
actual = train.iloc[:, 2:].to_numpy(float)
x = actual.clip(0)
units = pd.factorize(train.unit)[0]
sku = train.sku.astype(str).to_numpy()
assert train.sku.is_unique and len(months) == 35
assert sample.id.is_unique and set(test.id) == set(sample.id)
WINTER_WEIGHTS = (0.40, 0.25, 0.35)


def features(x, h):
    """h = 0, 1, 2. Все признаки используют только видимую историю."""
    n = x.shape[1]
    k = n + h - 12
    # Общая сезонность по медиане относительных продаж внутри года.
    cycles = [x[:, j : j + 12] for j in range(0, n - 11, 12)]
    profiles = []
    for year in cycles:
        avg = year.mean(1)
        keep = (year > 0).sum(1) >= 10
        profiles.append(np.median(year[keep] / avg[keep, None], axis=0))
    season = np.mean(profiles, axis=0).clip(0.2)
    adj = x / season[np.arange(n) % 12]
    level = (
        0.5 * adj[:, -3:].mean(1) + 0.3 * adj[:, -6:].mean(1) + 0.2 * adj[:, -12:].mean(1)
    ).clip(1)
    scale = level * season[k % 12]
    a = adj / level[:, None]
    past = a[:, k]
    cols = [
        np.log1p(level),
        units,
        np.full(len(x), h),
        a[:, -12:].std(1),
        (x[:, -12:] == 0).sum(1),
        np.median(a[:, -12:], axis=1),
        past,
    ]
    cols.extend(a[:, -6:].T)
    cols.extend(a[:, k - 2 : k + 3].T)
    for w in (2, 3, 6):
        recent = a[:, -w:].mean(1)
        prev = a[:, max(0, n - 12 - w) : n - 12].mean(1)
        cols.extend([recent, prev, recent / (0.1 + prev)])
    near = a[:, k - 1 : k + 2].mean(1)
    prev = a[:, n - 15 : n - 12].mean(1)
    trend = ((a[:, -3:].mean(1) + 0.15) / (prev + 0.15)).clip(0.45, 2)
    analog = (0.55 * past + 0.45 * near) * trend**0.65
    cols.extend([analog, near, past * trend, a[:, -1] / (0.1 + a[:, -13])])
    return np.column_stack(cols), scale, analog


def initial_model(end):
    """Первая модель. Сохраняем для сопоставления с первыми двумя посылками."""
    x = actual[:, :end].clip(0)
    rows, targets, weights = [], [], []
    for t in range(15, end):
        for h in range(min(3, end - t)):
            f, s, _ = features(x[:, :t], h)
            rows.append(f)
            targets.append(x[:, t + h] / s)
            weights.append(s**0.28)
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=95,
        learning_rate=0.075,
        max_leaf_nodes=15,
        min_samples_leaf=85,
        l2_regularization=1,
        early_stopping=False,
        random_state=42,
    )
    model.fit(np.vstack(rows), np.concatenate(targets), sample_weight=np.concatenate(weights))
    result = []
    for h in range(3):
        f, s, analog = features(x, h)
        ml = model.predict(f).clip(0) * s
        # Сглаживание по двум прошлым годам с поправкой на текущий уровень.
        old = x[:, end + h - 24] if end >= 27 else x[:, end + h - 12]
        last = x[:, end + h - 12]
        seasonal = 0.65 * last + 0.35 * old
        ref = x[:, end - 15 : end - 12].mean(1)
        if end >= 27:
            ref = 0.65 * ref + 0.35 * x[:, end - 27 : end - 24].mean(1)
        ratio = ((x[:, -3:].mean(1) + 0.15 * s) / (ref + 0.15 * s)).clip(0.45, 2)
        adjusted = np.minimum(seasonal * ratio**0.75, 2.5 * s)
        result.append([ml, adjusted, s, last, 0.75 * ml + 0.25 * adjusted])
    pred = np.array(result).transpose(1, 2, 0)
    pred[:, (x == 0).all(axis=1), :] = 0
    return pred[0], pred[-1]


def frame(y, dates):
    ids = [f"{i}_{m}" for i in sku for m in dates]
    return pd.DataFrame({"id": ids, "prediction": y.ravel().round(4)})


def metrics(hist, truth, y):
    err = np.abs(truth - y)
    scale = np.abs(hist[:, 12:] - hist[:, :-12]).mean(axis=1)
    valid = scale > 0
    mase = err.mean(axis=1)[valid] / scale[valid]
    return [
        err.sum() / np.abs(truth).sum(),
        np.median(mase),
        (mase < 1).mean(),
        valid.sum(),
        err.sum(),
        np.abs(truth).sum(),
    ]


def profiles(t):
    z = x[:, :t]
    a = z[:, -12:]
    base = a.mean(1).clip(1)
    # Сглаживаем профиль каждого товара по двум последним годам.
    b = np.maximum(0, t - 24)
    prev = z[:, b : t - 12]
    r = a / base[:, None]
    sm = r.copy()
    if prev.shape[1]:
        p = prev.shape[1]
        old = prev / (prev.mean(1)[:, None] + 1) * r[:, -p:].mean(1)[:, None]
        sm[:, -p:] = 0.6 * r[:, -p:] + 0.4 * old
    good = (a > 0).sum(1) >= 10

    # Ищем 45 похожих рядов, исключая сам товар и короткие истории.
    q = np.log(sm + 0.22)
    q -= q.mean(1, keepdims=True)
    f = np.c_[q, 0.8 * (np.roll(q, 1, 1) + q + np.roll(q, -1, 1)), 0.18 * np.log(base)]
    g = (f * f).sum(1)
    dist = g[:, None] + g - 2 * f @ f.T + 0.6 * (units[:, None] != units)
    dist[:, ~good] = 1e5
    np.fill_diagonal(dist, 1e6)
    idx = np.argpartition(dist, 45, axis=1)[:, :45]
    peer = np.median(sm[idx], axis=1).clip(0.025)
    peer /= peer.mean(1, keepdims=True)
    return sm, peer


def feats(t):
    z = x[:, :t]
    sm, peer = profiles(t)
    a = z[:, -12:]
    base = a.mean(1).clip(1)
    r = a / base[:, None]
    norm = z / peer[:, np.arange(-t, 0) % 12]
    level = 0.45 * norm[:, -3:].mean(1) + 0.3 * norm[:, -6:].mean(1) + 0.25 * base
    scale = (level.clip(1)[:, None] * peer[:, :3]).clip(1)
    v = norm / level.clip(1)[:, None]
    basic = [units, np.log1p(base), v[:, -12:].std(1), (a == 0).sum(1), np.median(v[:, -12:], 1)]
    basic.extend(v[:, -6:].T)
    basic.extend(r[:, -4:].T)
    trend = []
    for w in (1, 2, 3, 6):
        u = z[:, -w:].mean(1)
        past = z[:, max(0, t - 12 - w) : t - 12].mean(1)
        rr = (u + 0.1 * base) / (past + 0.1 * base)
        trend.append(rr)
        basic.extend([v[:, -w:].mean(1), rr, past / base])
    fs = []
    for h in range(3):
        around = sm[:, [(h - 1) % 12, h, h + 1]].mean(1)
        own = sm[:, h] / peer[:, h]
        cols = basic + [
            np.full(len(train), h),
            peer[:, h],
            own,
            sm[:, h],
            around,
            r[:, h],
            r[:, h] / peer[:, h],
            around / peer[:, h],
            peer[:, h] / peer[:, -1],
            peer[:, h] / peer[:, -3:].mean(1),
        ]
        cols.extend(v[:, t - 12 + h - 2 : t - 12 + h + 3].T)
        cols.extend([a[:, h] * tr**0.75 / scale[:, h] for tr in trend])
        fs.append(np.array(cols).T)
    return np.stack(fs, axis=1), scale


def peer_boost(end, data):
    """Обучаем два бустинга. В обучающую выборку попадают только известные ответы."""
    rows = []
    y = []
    w = []
    for t in range(15, end):
        f, s, *_ = data[t]
        m = min(3, end - t)
        rows.extend(f[:, :m])
        y.extend(x[:, t : t + m] / s[:, :m])
        w.extend(s[:, :m])
    f, s = data[end]
    F = np.vstack(rows)
    Y = np.concatenate(y)
    W = np.concatenate(w)
    pred = {}
    for i, (loss, power) in enumerate([("absolute_error", 0.38), ("squared_error", 0.23)]):
        model = HistGradientBoostingRegressor(
            loss=loss,
            max_iter=90,
            max_leaf_nodes=13,
            min_samples_leaf=90,
            learning_rate=0.075,
            l2_regularization=2,
            early_stopping=False,
            random_state=21,
        )
        model.fit(F, Y if i == 0 else np.log(Y + 0.12), sample_weight=W**power)
        b = model.predict(f.reshape(len(train) * 3, -1)).reshape(-1, 3)
        pred["tree" + str(i)] = s * (b if i == 0 else np.exp(b) - 0.12).clip(0)

    return 0.4 * pred["tree0"] + 0.6 * pred["tree1"]


def prior(t):
    z = x[:, t - 11 : t]
    base = (0.50 * z[:, -3:].mean(1) + 0.25 * z[:, -1] + 0.25 * z.mean(1)).clip(1)
    a = z / base[:, None]
    f = np.c_[
        a,
        np.log(base),
        a.std(1),
        a[:, :3].mean(1),
        a[:, -3:].mean(1),
        a[:, 4:8].mean(1),
        units,
        a[:, -1] / (0.1 + a[:, -2]),
        a[:, -2:].mean(1),
        np.median(a, 1),
        a.max(1),
        a.min(1),
    ]
    return f, base


def calendar_trees(t):
    """По 11 месяцам прошлого года учим переход к следующим трём месяцам."""
    f, b = prior(t)
    g, c = prior(t - 12)
    y = x[:, t - 12 : t - 9] / c[:, None]
    model = ExtraTreesRegressor(
        n_estimators=220, min_samples_leaf=13, max_features=0.7, n_jobs=3, random_state=123
    )
    pred = model.fit(g, np.log(y + 0.12), sample_weight=c**0.35).predict(f)
    pr = b[:, None] * (np.exp(pred) - 0.12).clip(0)

    return pr


def models(end, cache):
    boost, original = initial_model(end)
    peer = peer_boost(end, cache)
    trees = calendar_trees(end)
    w_peer, w_trees, w_original = WINTER_WEIGHTS
    assert np.isclose(sum(WINTER_WEIGHTS), 1)
    winter = w_peer * peer + w_trees * trees + w_original * original
    return dict(
        boost=boost,
        blend=original,
        peer=peer,
        trees=trees,
        ensemble=0.5 * trees + 0.5 * peer,
        winter=winter,
    )


def validate(cache, ends, filename):
    records = []
    for end in ends:
        hist = actual[:, :end]
        truth = actual[:, end : end + 3]
        candidates = dict(
            year=hist[:, -12:-9], last=hist[:, -1:], mean=hist[:, -12:].mean(1, keepdims=True)
        )
        candidates.update(models(end, cache))
        for name, y in candidates.items():
            records.append([months[end], name, *metrics(hist, truth, y)])
        if end == 32:
            frame(candidates["winter"], months[end : end + 3]).to_csv(
                ROOT / ("demo_validation.csv" if filename == "demo.csv" else "validation.csv"),
                index=False,
            )
    scores = pd.DataFrame(
        records,
        columns=[
            "start",
            "method",
            "WAPE",
            "median_MASE",
            "share_below_1",
            "n",
            "abs_error",
            "abs_sales",
        ],
    )
    scores.to_csv(ROOT / filename, index=False)
    print(scores.pivot(index="start", columns="method", values="WAPE").T)
    totals = scores.groupby("method")[["abs_error", "abs_sales"]].sum()
    print(totals.abs_error / totals.abs_sales)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--validate", action="store_true", help="Проверить четыре периода и создать посылку"
    )
    parser.add_argument(
        "--demo", action="store_true", help="Проверить осень без перезаписи submission.csv"
    )
    args = parser.parse_args()
    start = perf_counter()
    cache = {t: feats(t) for t in range(15, (32 if args.demo else len(months)) + 1)}
    if args.demo:
        validate(cache, [32], "demo.csv")
        return
    if args.validate:
        validate(cache, [23, 26, 29, 32], "scores.csv")
    preds = models(len(months), cache)
    dates = sorted(test.month.unique())
    assert dates == ["2021-12", "2022-01", "2022-02"]
    for key, path in [("winter", "submission.csv"), ("ensemble", "submission_ensemble.csv")]:
        result = frame(preds[key], dates).set_index("id").loc[sample.id].reset_index()
        assert result.id.equals(sample.id) and len(result) == 4968
        assert np.isfinite(result.prediction).all() and (result.prediction >= 0).all()
        result.to_csv(ROOT / path, index=False, float_format="%.4f", lineterminator="\r\n")
    print(f"Готово за {perf_counter()-start:.1f} с")


if __name__ == "__main__":
    main()
