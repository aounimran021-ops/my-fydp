"""
fault_detection.py

Fault detection for the IEEE 33-bus feeder (final year project, objective 3).

What the script does, in order:
  1. reads the feeder data (lines and loads) from the Excel plan file
  2. runs a load flow to get normal voltages and currents
  3. runs a short-circuit study to get fault currents and voltages
  4. builds a labelled dataset with one row per scenario
  5. trains four XGBoost models and prints how well they do

To run it:   python fault_detection.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

# =====================================================================
# Settings - these are the only things you should need to touch
# =====================================================================
EXCEL_FILE = "IEEE33_Fault_Dataset_Plan_with_ETAP_SC_1.xlsx"   # keep it next to this script
QUICK_TEST = False      # True gives a small dataset, handy to check the script runs (about a minute)
USE_NOISE = True        # real meters are never perfect, so add a little measurement error
DO_TUNING = False       # True tries 9 hyperparameter combinations per model, but takes longer
rng = np.random.default_rng(42)      # fixed seed so every run gives the same numbers

# =====================================================================
# Step 1: feeder data
# =====================================================================
V_LL = 12660.0                        # line-to-line voltage in volts
V_PHASE = V_LL / np.sqrt(3)           # phase voltage in volts
S_BASE = 100e6                        # base power = 100 MVA
Z_BASE = V_LL ** 2 / S_BASE           # base impedance, comes out as 1.6028 ohm
I_BASE = S_BASE / (np.sqrt(3) * V_LL) # base current, comes out as about 4560 A
a = np.exp(2j * np.pi / 3)            # the usual "a" operator, 1 at 120 degrees

# The grid behind bus 1: 250 MVA with X/R = 10, converted to per-unit
GRID_MVA, XR = 250, 10
Z_source = (100 / GRID_MVA) * (1 + 1j * XR) / np.sqrt(1 + XR ** 2)

# Reactances of the generators and motors (per-unit on their own rating)
DG_X1, DG_X0 = 0.19, 0.07
MOTOR_X = 0.20
DG_SIZE_MW = {25: 0.901, 30: 1.435}                       # which bus has which generator
DG_CASES = {"DG0": [], "DG1": [25], "DG2": [30], "DG3": [25, 30]}

# Lines come from the ETAP load-flow sheet (the reconfigured network)
lines = pd.read_excel(EXCEL_FILE, sheet_name="LF_Branches")
lines = lines[lines["Case_ID"] == "N0001"]
from_bus = lines["From bus"].astype(int).values - 1      # minus 1 because Python starts counting at 0
to_bus = lines["To bus"].astype(int).values - 1
R_ohm = lines["R (ohm)"].astype(float).values
X_ohm = lines["X (ohm)"].astype(float).values
n_lines = len(lines)

Z1_line = (R_ohm + 1j * X_ohm) / Z_BASE                  # positive-sequence impedance in per-unit
Z0_line = 3 * Z1_line                                    # zero sequence taken as 3x positive, like the report
Z0_line[0] = (0.04544 + 0.08951j) / Z_BASE               # cable 1 uses the value from the ETAP library

# Current rating of every line: the first 6 are cables 1-6 (404 A), the rest are 199 A
rating_A = np.array([404.0] * 6 + [199.0] * (n_lines - 6))

# Bus loads at 100 % loading, read from the plan workbook
loads = pd.read_excel(EXCEL_FILE, sheet_name="Fault_Locations")
loads = loads[pd.to_numeric(loads["Bus"], errors="coerce").notna()]   # throw away the text rows
P_load = np.zeros(33)   # MW
Q_load = np.zeros(33)   # Mvar
for _, row in loads.iterrows():
    P_load[int(row["Bus"]) - 1] = row["P load (kW)"] / 1000
    Q_load[int(row["Bus"]) - 1] = row["Q load (kvar)"] / 1000


def make_ybus(line_impedances):
    """Builds the 33 x 33 admittance matrix, basically a table of how the buses are connected."""
    Y = np.zeros((33, 33), complex)
    for k in range(n_lines):
        f, t = from_bus[k], to_bus[k]
        y = 1 / line_impedances[k]
        Y[f, f] += y
        Y[t, t] += y
        Y[f, t] -= y
        Y[t, f] -= y
    return Y


Y_lines = make_ybus(Z1_line)          # this never changes, so we only build it once


# =====================================================================
# Step 2: load flow (normal operation, no fault)
# =====================================================================
def load_flow(load_percent, dg_buses, scatter):
    """Finds the voltages and currents for one operating point.
    Each load is 80 % constant power and 20 % constant impedance, same as ETAP."""
    P = P_load * load_percent / 100 * scatter / 100       # load in per-unit on 100 MVA
    Q = Q_load * load_percent / 100 * scatter / 100

    P_gen = np.zeros(33)                                   # power the generators push in
    for b in dg_buses:
        P_gen[b - 1] = DG_SIZE_MW[b] / 100

    # the 20 % constant-impedance part can go straight into the admittance matrix
    Y = Y_lines + np.diag(0.2 * (P - 1j * Q))
    Y_nn = Y[1:, 1:]                                       # same matrix without bus 1 (the slack bus)
    Y_n1 = Y[1:, 0]                                        # how every other bus is tied to bus 1
    # the 80 % constant-power part is treated as a power injection
    S = P_gen - 0.8 * (P + 1j * Q)

    V = np.ones(32, complex)                               # first guess: 1.0 pu everywhere
    Y_inv = np.linalg.inv(Y_nn)
    converged = False
    for _ in range(100):                                   # keep correcting the guess until it settles
        I = np.conj(S[1:] / V)                             # current at each bus for the present voltages
        V_new = Y_inv @ (I - Y_n1 * 1.0)                   # new voltages, bus 1 is fixed at 1.0 pu
        if np.max(np.abs(V_new - V)) < 1e-9:
            converged = True
        V = V_new
        if converged:
            break
    V = np.concatenate([[1.0 + 0j], V])                    # put bus 1 back in front
    if np.min(np.abs(V)) < 0.5:
        converged = False                                  # a voltage this low means collapse, so reject it

    I_line = (V[from_bus] - V[to_bus]) / Z1_line           # Ohm's law on every line
    I_head = I_line[0]                                     # line 1 is the feeder head
    S_head = V[0] * np.conj(I_head) * 100000               # power leaving the substation in kVA
    return dict(V=V, I_head=I_head, P_head=S_head.real, Q_head=S_head.imag,
                loading=np.max(np.abs(I_line) * I_BASE / rating_A) * 100,
                losses_kW=np.sum(np.abs(I_line) ** 2 * Z1_line.real) * 100000,
                converged=converged)


# =====================================================================
# Step 3: short circuit
# =====================================================================
def make_zbus(load_percent, dg_buses):
    """Gives the impedance matrices we need during a fault:
    Zbus1 for positive/negative sequence and Zbus0 for zero sequence."""
    Y1 = make_ybus(Z1_line)
    Y0 = make_ybus(Z0_line)
    Y1[0, 0] += 1 / Z_source                               # the grid sits at bus 1
    Y0[0, 0] += 1 / Z_source
    for bus in range(2, 34):                               # motors push current into the fault too (not zero sequence)
        motor_MVA = 0.8 * np.hypot(P_load[bus - 1], Q_load[bus - 1]) * load_percent / 100
        if motor_MVA > 0:
            Y1[bus - 1, bus - 1] += 1 / (1j * MOTOR_X * 100 / motor_MVA)
    for b in dg_buses:                                     # so do the generators
        Y1[b - 1, b - 1] += 1 / (1j * DG_X1 * 100 / DG_SIZE_MW[b])
        Y0[b - 1, b - 1] += 1 / (1j * DG_X0 * 100 / DG_SIZE_MW[b])
    return np.linalg.inv(Y1), np.linalg.inv(Y0)            # inverting Y gives the Z matrix


# fault name -> (basic fault type, how many phases to shift it by)
# B and C faults are just the A fault moved over, because the network is balanced
FAULTS = {"SLG-A": ("SLG", 0), "SLG-B": ("SLG", 1), "SLG-C": ("SLG", 2),
          "LL-BC": ("LL", 0), "LL-CA": ("LL", 1), "LL-AB": ("LL", 2),
          "LLG-BC": ("LLG", 0), "LLG-CA": ("LLG", 1), "LLG-AB": ("LLG", 2),
          "LLL": ("LLL", 0), "HIF": ("SLG", 0)}


def sequence_currents(kind, Z1, Z0, Rf):
    """Returns I0, I1, I2 for a fault, given the impedances seen from the fault bus
    and the fault resistance. The pre-fault voltage E is 1.0 pu (ANSI method, same as ETAP)."""
    E = 1.0
    Z2 = Z1                                                # negative sequence equals positive here
    if kind == "LLL":
        I1 = E / (Z1 + Rf)
        return 0, I1, 0
    if kind == "SLG":
        I = E / (Z1 + Z2 + Z0 + 3 * Rf)                    # the three sequence networks are in series
        return I, I, I
    if kind == "LL":
        I1 = E / (Z1 + Z2 + Rf)
        return 0, I1, -I1
    if kind == "LLG":
        Zg = Z0 + 3 * Rf
        I1 = E / (Z1 + Z2 * Zg / (Z2 + Zg))                # negative and zero are in parallel
        return -I1 * Z2 / (Z2 + Zg), I1, -I1 * Zg / (Z2 + Zg)


def to_phases(x0, x1, x2):
    """Sequence components to phases A, B, C."""
    return np.array([x0 + x1 + x2, x0 + a ** 2 * x1 + a * x2, x0 + a * x1 + a ** 2 * x2])


def to_sequence(abc):
    """Phases A, B, C to sequence components (0, 1, 2)."""
    A, B, C = abc
    return (A + B + C) / 3, (A + a * B + a ** 2 * C) / 3, (A + a ** 2 * B + a * C) / 3


def simulate_fault(fault_name, bus, Rf_ohm, lf, Zbus1, Zbus0):
    """Applies one fault and returns the phase voltages at all buses (3 x 33)
    and the phase currents at the feeder head (3)."""
    kind, shift = FAULTS[fault_name]
    f = bus - 1
    I0, I1, I2 = sequence_currents(kind, Zbus1[f, f], Zbus0[f, f], Rf_ohm / Z_BASE)

    # the fault current pulls every bus voltage down by  Z(bus, fault) x I
    V1 = lf["V"] - Zbus1[:, f] * I1          # positive sequence starts from the normal voltage
    V2 = -Zbus1[:, f] * I2                   # negative sequence starts from zero
    V0 = -Zbus0[:, f] * I0                   # zero sequence starts from zero

    # head current = what it was before the fault + the change the fault causes
    I1_head = lf["I_head"] + (V1[0] - V1[1] - (lf["V"][0] - lf["V"][1])) / Z1_line[0]
    I2_head = (V2[0] - V2[1]) / Z1_line[0]
    I0_head = (V0[0] - V0[1]) / Z0_line[0]

    I_head = to_phases(I0_head, I1_head, I2_head)
    V_bus = np.array([to_phases(V0[k], V1[k], V2[k]) for k in range(33)]).T   # 3 phases x 33 buses
    return np.roll(V_bus, shift, axis=0), np.roll(I_head, shift)               # shift the phases for B and C faults


def healthy_state(lf):
    """No fault: the three phases are perfectly balanced."""
    V_bus = np.array([lf["V"], a ** 2 * lf["V"], a * lf["V"]])
    I_head = lf["I_head"] * np.array([1, a ** 2, a])
    return V_bus, I_head


# =====================================================================
# Step 4: build the dataset
# =====================================================================
def add_noise(x, size):
    """Imitates meter error: a small random change in size plus a tiny angle error."""
    if not USE_NOISE:
        return x
    return x * (1 + size * rng.standard_normal(x.shape)) * np.exp(1j * 0.005 * rng.standard_normal(x.shape))


def make_row(V_bus, I_head, lf, load_percent, dg_buses):
    """Turns one simulated state into one row of features, i.e. what the SCADA system would actually see."""
    V_bus = add_noise(V_bus, 0.003)                  # 0.3 % error on voltage
    I_head = add_noise(I_head, 0.01)                 # 1 % error on current
    V_head = V_bus[:, 0]                             # bus 1 is the feeder head

    I0, I1, I2 = [abs(x) * I_BASE for x in to_sequence(I_head)]      # in amps
    V0, V1, V2 = [abs(x) for x in to_sequence(V_head)]               # in per-unit
    S = np.sum(V_head * V_PHASE * np.conj(I_head * I_BASE)) / 1000   # total power in kVA
    V_min_per_bus = np.abs(V_bus).min(axis=0)        # lowest of the three phase voltages at each bus
    I_phases = np.abs(I_head) * I_BASE
    pre_fault_I = abs(lf["I_head"]) * I_BASE

    row = dict(Load_pct=load_percent, DG_MW=sum(DG_SIZE_MW[b] for b in dg_buses),
               Va=abs(V_head[0]), Vb=abs(V_head[1]), Vc=abs(V_head[2]),
               Ia=I_phases[0], Ib=I_phases[1], Ic=I_phases[2],
               I0=I0, I1=I1, I2=I2, V0=V0, V1=V1, V2=V2,
               P_head=S.real, Q_head=S.imag,
               Vmin=V_min_per_bus.min(), Vmax=np.abs(V_bus).max(),
               I2_over_I1=I2 / max(I1, 1e-9),
               Current_ratio=I_phases.max() / pre_fault_I)
    for bus in range(2, 34):
        row[f"V_bus{bus}"] = V_min_per_bus[bus - 1]
    return row


def state_label(lf):
    """Safe or Stressed, using the rule from Section 4.5 of the report."""
    v = np.abs(lf["V"])
    if v.min() < 0.95 or v.max() > 1.05 or lf["loading"] >= 80 or lf["P_head"] < 0:
        return "Stressed"
    return "Safe"


print("STEP 4: building the dataset ...")
if QUICK_TEST:
    buses = [2, 6, 12, 18, 25, 33]
    loads_list, resistances = [50, 100, 150], [0, 10]
else:
    buses = list(range(2, 34))
    loads_list, resistances = [50, 75, 100, 125, 150], [0, 1, 5, 10, 50]

fault_names = ["SLG-A", "SLG-B", "SLG-C", "LL-AB", "LL-BC", "LL-CA",
               "LLG-AB", "LLG-BC", "LLG-CA", "LLL"]
rows = []

# ---- fault scenarios ----
for dg_name, dg_buses in DG_CASES.items():
    for load in loads_list:
        Zbus1, Zbus0 = make_zbus(load, dg_buses)      # only depends on load and DG case, so do it once here
        for bus in buses:
            # every fault type with every resistance, plus the high-impedance faults (SLG-A at 100/250/500 ohm)
            cases = [(name, rf) for name in fault_names for rf in resistances]
            cases += [("HIF", rf) for rf in (100, 250, 500)]
            for name, rf in cases:
                scatter = 1 + 0.10 * (2 * rng.random(33) - 1)        # each bus load varies by up to +/-10 %
                lf = load_flow(load, dg_buses, scatter)
                if not lf["converged"]:
                    continue
                V_bus, I_head = simulate_fault(name, bus, rf, lf, Zbus1, Zbus0)
                row = make_row(V_bus, I_head, lf, load, dg_buses)
                row.update(Fault_Bus=bus, Rf=rf, Label_Detect="Fault", Label_Type=name,
                           Label_Location=bus, Label_State="Fault")
                rows.append(row)

# ---- normal and stressed scenarios (no fault) ----
repeats = 3 if QUICK_TEST else 15
for dg_name, dg_buses in DG_CASES.items():
    for dg_on in ([True] if dg_name == "DG0" else [True, False]):      # generators running or tripped
        used_dg = dg_buses if dg_on else []
        for load in range(25, 201, 5):
            for _ in range(repeats):
                scatter = 1 + 0.10 * (2 * rng.random(33) - 1)
                lf = load_flow(load, used_dg, scatter)
                if not lf["converged"]:
                    continue
                V_bus, I_head = healthy_state(lf)
                row = make_row(V_bus, I_head, lf, load, used_dg)
                row.update(Fault_Bus=0, Rf=0, Label_Detect="Normal", Label_Type="None",
                           Label_Location=0, Label_State=state_label(lf))
                rows.append(row)

data = pd.DataFrame(rows)
data.to_csv("fault_dataset.csv", index=False)
print(f"   {len(data)} samples saved to fault_dataset.csv")
print(data["Label_Detect"].value_counts().to_string(), "\n")

# =====================================================================
# Step 5: train the XGBoost models
# =====================================================================
# Inputs for the model. The answers (fault type, bus, Rf) are left out on purpose,
# otherwise the model would just be handed the solution.
features = [c for c in data.columns
            if c not in ["Fault_Bus", "Rf", "Label_Detect", "Label_Type",
                         "Label_Location", "Label_State"]]

# 70 % train, 15 % validation, 15 % test, with the same mix of fault types in each part
group = np.where(data["Label_Type"] == "None", "None-" + data["Label_State"], data["Label_Type"])
train_idx, rest_idx = train_test_split(np.arange(len(data)), test_size=0.30, random_state=42, stratify=group)
val_idx, test_idx = train_test_split(rest_idx, test_size=0.50, random_state=42, stratify=group[rest_idx])

# The four jobs: name -> (column with the answer, only use fault rows?)
tasks = {"detect": ("Label_Detect", False), "type": ("Label_Type", False),
         "location": ("Label_Location", True), "state": ("Label_State", False)}

# The hyperparameters we picked in Table 5.1 of the report
best_settings = dict(n_estimators=300, max_depth=5, learning_rate=0.1,
                     subsample=0.8, colsample_bytree=0.8, gamma=0, reg_lambda=1)
if QUICK_TEST:
    best_settings["n_estimators"] = 60

results = []
for task, (label_col, faults_only) in tasks.items():
    print(f"--- {task} ---")
    d = data[data["Label_Detect"] == "Fault"] if faults_only else data
    keep = d.index.values
    tr, va, te = [np.intersect1d(idx, keep) for idx in (train_idx, val_idx, test_idx)]

    encoder = LabelEncoder().fit(d[label_col].astype(str))              # XGBoost wants numbers, not words
    y_all = pd.Series(encoder.transform(data.loc[keep, label_col].astype(str)), index=keep)
    X = data[features]
    weights = compute_sample_weight("balanced", y_all[tr])             # so rare classes aren't ignored

    # optional tuning: try a few depths and learning rates, keep whichever does best on validation
    settings_to_try = [best_settings]
    if DO_TUNING:
        settings_to_try = [dict(best_settings, max_depth=dp, learning_rate=lr)
                           for dp in (3, 5, 7) for lr in (0.05, 0.1, 0.2)]
    best_score, model = -1, None
    for s in settings_to_try:
        m = XGBClassifier(**s, random_state=42)
        m.fit(X.loc[tr], y_all[tr], sample_weight=weights)
        score = f1_score(y_all[va], m.predict(X.loc[va]), average="macro")
        if score > best_score:
            best_score, model, chosen = score, m, s

    # the final exam: the test set, touched only this once
    pred = model.predict(X.loc[te])
    truth = y_all[te].values
    acc = accuracy_score(truth, pred) * 100
    f1 = f1_score(truth, pred, average="macro")
    line = f"accuracy {acc:.2f} %   F1 (macro) {f1:.3f}"

    fnr = None
    if task in ("detect", "state"):                                    # FNR = share of real faults we missed
        fault_code = list(encoder.classes_).index("Fault")
        real = truth == fault_code
        fnr = np.mean(pred[real] != fault_code) * 100
        line += f"   FNR {fnr:.2f} %"
    print(line)
    if task in ("detect", "state"):
        cm = confusion_matrix(truth, pred)
        print(pd.DataFrame(cm, index=encoder.classes_, columns=encoder.classes_).to_string(), "\n")

    model.save_model(f"xgb_{task}.json")                              # saved so the dashboard can use it later
    results.append(dict(Task=task, Accuracy_pct=round(acc, 2),
                        FNR_pct=None if fnr is None else round(fnr, 2), F1=round(f1, 3)))

print("\nSUMMARY (Table 5.2):")
print(pd.DataFrame(results).to_string(index=False))
