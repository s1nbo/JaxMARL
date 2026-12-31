#!/bin/bash
# Succeeds only in the job of an array that finishes last, so that it can make the
# report. Every job calls this at its end:
#   bash hpc/last_one.sh runs/exploit_overcooked name && make the report
# The marks stay, so jobs submitted again after a stop count with the earlier ones.
set -euo pipefail
marks="$1/finished_$2"
mkdir -p "$marks"
touch "$marks/$SLURM_ARRAY_TASK_ID"
for ((i = SLURM_ARRAY_TASK_MIN; i <= SLURM_ARRAY_TASK_MAX; i++)); do
    [ -e "$marks/$i" ] || { echo "The report is left to a later job, $i is not done"; exit 1; }
done
# if two jobs end at the same moment, only one gets the folder
mkdir "$marks/report_by_$SLURM_ARRAY_JOB_ID"
