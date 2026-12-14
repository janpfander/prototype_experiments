from pathlib import Path

FD = Path(__file__).resolve().parents[2]          # the pipeline folder (holds design.yaml)
TEMPLATE = FD / "vendor" / "submission_template"
MATERIALS = FD / "materials"
RUNS = FD / "runs"


def out_root(design: dict) -> Path:
    """Outputs of one result store: runs/<study>/<store>/ (gen/, cells/, run_log.csv, for_analysis/).
    Kept apart per store so test runs never mix with the real answers."""
    return RUNS / design["study"] / design.get("store", "results")
