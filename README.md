# Cyber-Secured XGBoost Dashboard for Substation Feeder Fault Prediction

Final Year Design Project, Department of Electrical Engineering, NED University.
This repository holds the machine-learning part (objective 3): dataset generation
for the IEEE 33-bus feeder and XGBoost fault models.

## What it does
1. Reads the IEEE 33-bus network (reconfigured, with DGs at buses 25 and 30) from the plan workbook.
2. Runs a load flow and a symmetrical-component short-circuit study.
3. Builds a labelled dataset (fault detection, type, location, and Safe/Stressed/Fault state).
4. Trains four XGBoost models and prints accuracy, FNR and F1.

## Run
    pip install -r requirements.txt
    python simple_fault_project.py

Put `IEEE33_Fault_Dataset_Plan_with_ETAP_SC_1.xlsx` (the project plan workbook,
not included in this repository) in the same folder.
Set `QUICK_TEST = True` at the top of the script for a fast check.

## Notes
- The dataset is ETAP-calibrated simulation, not ETAP runs. The load flow matches
  ETAP, and short-circuit currents match ETAP within about 4 % at the 8 studied buses.
- Generated files (fault_dataset.csv, xgb_*.json) and Excel files are not committed.
