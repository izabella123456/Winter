"""Сравнить прогноз с эталонной посылкой по идентификаторам."""
import argparse

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("reference")
parser.add_argument("candidate")
args = parser.parse_args()


def read(path):
    frame = pd.read_csv(path)
    if list(frame.columns) != ["id", "prediction"] or len(frame) != 4968:
        raise ValueError(f"Проверьте формат {path}")
    if not frame.id.is_unique or frame.id.isna().any():
        raise ValueError(f"Ошибка идентификаторов {path}")
    if not np.isfinite(frame.prediction).all() or (frame.prediction < 0).any():
        raise ValueError(f"Ошибка прогноза {path}")
    return frame.set_index("id").prediction


reference = read(args.reference)
candidate = read(args.candidate)
if not reference.index.equals(candidate.index):
    raise ValueError("Различаются идентификаторы или их порядок")
diff = (reference - candidate).abs()
print(f"Строк: {len(diff)}, отличий: {diff.ne(0).sum()}, максимум: {diff.max():.6f}")
if diff.max() > 0:
    raise SystemExit(1)
