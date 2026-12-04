"""Regenerate every result, table and figure from scratch: python run_all.py

Stages are added phase by phase. Raw data are downloaded only if data/raw/ is
empty; every later stage loads the local, hash-verified copy.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402

import config  # noqa: E402
from credit_assistant import data, design, timing  # noqa: E402


def stage_data() -> "data.pd.DataFrame":
    data.download_raw()
    df = data.load_dataset()
    data.codebook_table().to_csv(config.RESULTS / "codebook.csv", index=False)
    summary = {
        "source": f"UCI Machine Learning Repository, dataset id {config.UCI_DATASET_ID}",
        "doi": config.DATASET_DOI, "licence": config.DATASET_LICENCE,
        "licence_checked_on": config.LICENCE_CHECKED_ON,
        "sha256_german_data": data.sha256_of(config.RAW_FILE),
        "n_rows": int(len(df)), "n_attributes": len(data.FEATURES),
        "n_numerical": len(data.NUMERICAL), "n_categorical": len(data.CATEGORICAL),
        "missing_values": int(df[data.FEATURES].isna().sum().sum()),
        "class_counts": {"good (y=0)": int((df.y == 0).sum()), "bad (y=1)": int((df.y == 1).sum())},
        "personal_status_counts": df.personal_status_sex.value_counts().sort_index().to_dict(),
        "sex_counts": df.sex.value_counts().to_dict(),
        "age_group_counts": df.age_group.value_counts().to_dict(),
        "foreign_worker_counts": df.foreign_worker.value_counts().sort_index().to_dict(),
        "bad_rate_by_sex": df.groupby("sex").y.mean().round(4).to_dict(),
        "bad_rate_by_age_group": df.groupby("age_group").y.mean().round(4).to_dict(),
    }
    (config.RESULTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return df


def stage_splits(df) -> dict:
    payload = data.save_splits(df.y.to_numpy())
    rows = []
    for seed, s in payload["splits"].items():
        for part, idx in s.items():
            yy = df.y.to_numpy()[idx]
            rows.append({"seed": int(seed), "part": part, "n": len(idx), "n_bad": int(yy.sum()),
                         "bad_rate": round(float(yy.mean()), 4)})
    data.pd.DataFrame(rows).to_csv(config.RESULTS / "split_summary.csv", index=False)
    return payload


def stage_week1(df) -> None:
    data.dikw_table(df, index=0).to_csv(config.RESULTS / "dikw_table.csv", index=False)
    split = data.load_splits(config.SEED)
    table, info = timing.loop_vs_vector(df, split["train"])
    table.to_csv(config.RESULTS / "timing.csv", index=False)
    (config.RESULTS / "timing.json").write_text(json.dumps(info, indent=2))
    print(table.to_string(index=False))
    for step, v in info.items():
        print(f"{step}: allclose={v['allclose']}  speed-up={v['speedup_mean']:.1f}x")


def stage_week2() -> None:
    design.peas_table().to_csv(config.RESULTS / "peas.csv", index=False)
    design.task_environment_table().to_csv(config.RESULTS / "task_environment.csv", index=False)


def main() -> None:
    for d in (config.RESULTS, config.FIGURES, config.MODELS, config.LOGS, config.DATA_PROCESSED):
        d.mkdir(parents=True, exist_ok=True)
    df = stage_data()
    stage_splits(df)
    stage_week1(df)
    stage_week2()
    print("run_all: Phase 1 stages complete; outputs in results/")


if __name__ == "__main__":
    main()
