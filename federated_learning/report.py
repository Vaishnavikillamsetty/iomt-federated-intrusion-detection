"""
PURPOSE: Writes the result tables (results/FEDERATED_RESULTS.md) from the saved result files.
WHY:     No number is typed by hand, so the report always fits the real results.
HOW:     Part 1 uses the same averages as the website (backend/services/metrics_service.py).
         Part 2 lists the single runs behind them, and the easier row split of WUSTL.
RUN:     python federated_learning/report.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.metrics_service import EFFICIENCY_FILES, SUMMARY_FILE, MetricsService  # noqa: E402

OUT = PROJECT_ROOT / "results" / "FEDERATED_RESULTS.md"
EPS_ORDER = {"1": 0, "5": 1, "10": 2, "inf": 3}
PARTITIONS = {"iid": "same mix (IID)", "non_iid": "different mix (non-IID)"}


def percent(value: float) -> str:
    """One decimal place, as on the website. 99.96% must not become 100.0%."""
    text = f"{100 * value:.1f}"
    return "99.9%" if text == "100.0" and value < 1 else f"{text}%"


def eps_text(epsilon: str) -> str:
    return "no noise" if epsilon == "inf" else f"ε = {epsilon}"


def table(header: List[str], rows: List[List[Any]]) -> List[str]:
    """PURPOSE: Lines of one Markdown table, with an empty line at the end."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows] + [""]


# ----- Part 1: the main results (averages, the same numbers as on the website) -----


def main_results(dashboard: Dict[str, Any]) -> List[str]:
    datasets = dashboard["datasets"]
    names = {d["dataset_id"]: d["display_name"] for d in datasets}
    headline = eps_text(dashboard["headline_epsilon"])

    lines = [f"## 1. Main results (Normal or Attack, {headline})", ""]
    lines += table(
        ["Dataset", "Attack F1 (average)", "Lowest to highest run", "Runs", "Accuracy", "Precision", "Recall", "ROC-AUC", "False alarms"],
        [
            [
                d["display_name"],
                f"**{percent(s['f1_score'])}**",
                f"{percent(s['lowest'])} to {percent(s['highest'])}",
                s["runs"],
                percent(s["accuracy"]),
                percent(s["precision"]),
                percent(s["recall"]),
                f"{s['roc_auc']:.3f}",
                f"{100 * s['fpr']:.2f}%",
            ]
            for d in datasets
            for s in [d["detector"]]
        ],
    )

    lines += ["## 2. Attacks of the abstract", "", "Share of the test records of each attack that the main model finds.", ""]
    lines += table(
        ["Attack", *names.values()],
        [
            [row["attack"]]
            + [
                f"{percent(row['results'][d]['detection_rate'])} of {row['results'][d]['test_records']:,}"
                if row["results"].get(d)
                else "not in this dataset"
                for d in names
            ]
            for row in dashboard["attack_vectors"]
        ],
    )

    lines += ["Every attack type:", ""]
    lines += table(
        ["Dataset", "Attack type", "Test records", "Found"],
        [
            [d["display_name"], a["name"], f"{a['test_records']:,}", percent(a["detection_rate"])]
            for d in datasets
            for a in sorted(d["per_attack"], key=lambda a: a["detection_rate"])
        ],
    )

    lines += [
        "## 3. What privacy costs",
        "",
        "Attack F1: Normal or Attack. Macro F1: naming the attack type, where every type counts the same.",
        "The mix says whether every gateway has the same share of each attack.",
        "",
    ]
    lines += table(
        ["Dataset", "Gateways", "Score", *(eps_text(e) for e in EPS_ORDER)],
        [
            [d["display_name"], PARTITIONS[partition], name, *(percent(point[score]) for point in points)]
            for d in datasets
            for partition, points in d["privacy"].items()
            for score, name in (("attack_f1", "Attack F1"), ("macro_f1", "Macro F1"))
        ],
    )

    lines += ["## 4. Three ways to train (Attack F1)", ""]
    lines += table(
        ["Dataset", "All data in one place", "Federated", f"Federated with noise ({headline})"],
        [[d["display_name"], *(percent(v) for v in d["attack_f1_by_method"].values())] for d in datasets],
    )
    lines += [
        "On WUSTL the noisy model is better than the other two. Without noise the trees learn more details",
        "of the training bursts, and these details do not repeat in new bursts.",
        "",
    ]
    return lines


# ----- Part 2: size and speed, and the single runs -----


def efficiency(names: Dict[str, str]) -> List[str]:
    lines = [
        "## 5. Size and speed",
        "",
        "One gateway, one processor core, memory limit 512 MB. All methods are trained by three gateways.",
        "There is no score here, because this test trains its own models only to measure them.",
        "",
    ]
    rows = []
    for dataset, file_name in EFFICIENCY_FILES.items():
        for method, r in json.loads((PROJECT_ROOT / file_name).read_text(encoding="utf-8"))["methods"].items():
            rows.append(
                [
                    names[dataset],
                    method,
                    f"{r['global_model_size_kb']:.0f} KB",
                    f"{r['latency_1_record_p50_ms']:.2f} ms",
                    f"{r['client_train_memory_overhead_mb_mean']:.1f} MB",
                    f"{r['client_compute_sec_mean']:.2f} s",
                    f"{r['client_uploaded_kb_mean']:.0f} KB",
                    "yes" if r["fits_512mb_edge_budget"] else "no",
                ]
            )
    return lines + table(
        ["Dataset", "Method", "Model size", "Time for one record", "Training memory", "Training time", "Upload", "Fits 512 MB"], rows
    )


def single_runs(runs: List[Dict[str, Any]], names: Dict[str, str]) -> List[str]:
    lines = [
        "## 6. Single runs with Flower and SecAgg+",
        "",
        "These are the runs that made the saved models of the website.",
        "For WUSTL they use the **easier row split**: records of one attack burst can be in training and in the",
        "test, so the score looks better than it is. Do not use these WUSTL rows as the result of the project.",
        "",
    ]
    order = list(names)
    runs = sorted(
        runs,
        key=lambda r: (order.index(r["dataset"]), r["task"], r["partition"], EPS_ORDER[r["epsilon"]], r["seed"], r["key"]),
    )
    return lines + table(
        ["Dataset", "Question", "Gateways", "Privacy", "SecAgg+", "Seed", "Accuracy", "F1", "ROC-AUC", "Model size"],
        [
            [
                names[r["dataset"]] + (" (row split)" if r["dataset"] == "wustl_ehms" else ""),
                "Normal or Attack" if r["task"] == "binary" else "attack type",
                PARTITIONS[r["partition"]],
                eps_text(r["epsilon"]),
                "off" if r["key"].endswith("nosecagg") else "on",
                r["seed"],
                percent(r["accuracy"]),
                percent(r["f1"] if r["task"] == "binary" else r["macro_f1"]),
                f"{r['roc_auc']:.3f}",
                f"{r['model_file_kb']:.0f} KB",
            ]
            for r in runs
        ],
    )


def main() -> None:
    dashboard = MetricsService(PROJECT_ROOT).get_dashboard()
    names = {d["dataset_id"]: d["display_name"] for d in dashboard["datasets"]}
    runs = json.loads((PROJECT_ROOT / SUMMARY_FILE).read_text(encoding="utf-8"))["runs"]

    lines = [
        "# Results",
        "",
        "Written by `python federated_learning/report.py` from the saved result files. Do not edit by hand.",
        "",
        "- Three gateways train one LightGBM model per dataset with Flower. SecAgg+ hides the sums of each gateway.",
        "- ε (epsilon) is the privacy level: a smaller value means more noise. δ is 1e-5.",
        "- The noise is random, so every main score is an average of several runs.",
        "- WUSTL: a whole attack burst is only in training or only in the test. 5 test parts, each repeated 3 times",
        "  with noise and once without. This test calls the gateways directly, without Flower and SecAgg+. SecAgg+",
        "  only hides the sums, it does not change the total.",
        "- ECU-IoHT and CICIoMT2024: 3 runs at ε = 10, one run at the other levels.",
        "",
        *main_results(dashboard),
        *efficiency(names),
        *single_runs(runs, names),
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
