# Road accident risk

Estimate `accident_risk` from [Kaggle Playground S5E10](https://www.kaggle.com/competitions/playground-series-s5e10/data).

## Validation

A fixed 20% split (seed 42) is shared by all candidates. Classification splits preserve label proportions. Category codes use training levels only. The winning model is refit on all training rows. Model selection uses this same holdout, so the estimates may be optimistic.

The extended model adds `bend_speed=x.curvature*x.speed_limit**2, wet_dark=(x.weather=="rainy") & (x.lighting!="daylight")` to the original predictors.

| Model | RMSE |
|---|---:|
| constant | 0.1661731 |
| tree | 0.0641298 |
| boost | 0.0565566 |
| extended | 0.0566982 |
| Ridge + four residual boosters | **0.0561359** |

Risk estimates are clipped to [0, 1]. Check that reported accidents are available at prediction time before reuse.

## Reproduce

Place the CSV files listed in inputs.sha256 under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python refine.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
