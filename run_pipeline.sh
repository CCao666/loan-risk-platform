#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

split_file=${1:-reports/loan_split.csv}
if [[ "$split_file" != "--fresh-split" ]]; then
    case "$split_file" in
        reports/*) ;;
        *)
            printf 'The split must be a project-relative file under reports/: %s\n' "$split_file" >&2
            exit 1
            ;;
    esac

    for file in "$split_file" reports/model.joblib; do
        if [[ ! -s "$file" ]]; then
            printf 'Required experiment input is missing: %s\n' "$file" >&2
            exit 1
        fi
    done
fi

mkdir -p reports/experiments
report_dir=$(mktemp -d reports/experiments/workflow-XXXXXXXX)
printf 'Experiment output: %s\n' "$report_dir"

docker compose build data train
docker compose run --rm data dbt run --project-dir warehouse --profiles-dir warehouse

job=(docker compose run --rm
    -e "LOAN_REPORTS_DIR=/app/$report_dir"
    -e LOAN_TRAIN_THREADS=1
    -e OPENBLAS_NUM_THREADS=1
    -e OMP_THREAD_LIMIT=1
)
if [[ "$split_file" != "--fresh-split" ]]; then
    job+=(-e "LOAN_SPLIT_PATH=/app/$split_file" -e LOAN_PREPROCESSOR_MODEL=/app/reports/model.joblib)
fi

for module in train explain drift policy_robustness; do
    printf 'Running %s\n' "$module"
    "${job[@]}" train python -u -m "modeling.$module"
done

printf 'Finished. Reports: %s\n' "$report_dir"
