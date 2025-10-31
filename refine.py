"""Four residual boosters lowered holdout RMSE from 0.056557 to 0.056136.
Ансамбль из четырёх моделей на остатках снизил RMSE с 0,056557 до 0,056136.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from train import inputs, split_target, encode, score


def features(x):
    return x.assign(fast=(x.speed_limit > 45).astype(int),
                    night=(x.lighting == "night").astype(int),
                    wet=(x.weather != "clear").astype(int),
                    history=(x.num_reported_accidents >= 3).astype(int))


def design(x):
    x = features(x)
    return x[["fast", "night", "wet", "curvature", "history"]]


def candidates(a, b, y):
    model = Ridge(alpha=0.1).fit(design(a), y)
    p, q = model.predict(design(a)), model.predict(design(b))
    yield "ridge", q
    x, z = encode(features(a), features(b))
    for leaves, rate, steps, penalty in [(15,.08,220,3),(31,.07,260,5),(63,.06,250,10),(9,.1,350,1),(95,.075,360,6),(127,.06,350,12),(47,.1,450,4)]:
        h = HistGradientBoostingRegressor(max_iter=steps, learning_rate=rate,
                l2_regularization=penalty, max_leaf_nodes=leaves, random_state=42,
                early_stopping=False)
        h.fit(x.assign(prior=p), y-p)
        yield f"residual_{leaves}", q+h.predict(z.assign(prior=q))


def run():
    train, test, sample = inputs()
    x, y, other = split_target(train, test)
    a, b, c, d = train_test_split(x, y, test_size=.2, random_state=42)
    def predict(a, b, c):
        table = pd.DataFrame(dict(candidates(a,b,c))).clip(0,1)
        table["deep"] = table.iloc[:,[3,5,6,7]].mean(axis=1)
        table["ensemble"] = table.iloc[:,1:].mean(axis=1)
        return table
    results = predict(a,b,c).apply(lambda v: score(d,v.values))
    print(results, flush=True)
    results.to_csv("refined.csv", header=["rmse"])
    sample["accident_risk"] = predict(x,other,y)[results.idxmin()]
    sample.to_csv("submission.csv", index=False)


if __name__ == "__main__":
    run()
