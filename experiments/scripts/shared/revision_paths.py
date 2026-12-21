from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
PACKAGE=PROJECT/'outputs/revision'
BASE=PROJECT.parents[1]
CODE=PROJECT/'experiments/scripts'
INPUTS=PROJECT/'data/revision'
MATERIALS=PACKAGE/'materials'
RECORDS=PACKAGE/'records'
FIGURES=BASE/'翟博明 图表'
LEGACY=PACKAGE  # Compatibility variable; current results live under outputs/revision.
WORKFLOW_RECORDS=RECORDS/'table_workflow'

def relative_project(path):
    return Path(path).resolve().relative_to(PROJECT).as_posix()
