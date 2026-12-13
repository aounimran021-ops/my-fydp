"""
simple_fault_project.py
=======================
IEEE 33-bus feeder  ->  fault dataset  ->  XGBoost models.

STEP 1  Read the network (lines and loads) from your Excel file
STEP 2  Load flow          (normal operation: voltages and currents)
STEP 3  Short circuit      (fault currents and voltages, symmetrical components)
STEP 4  Build the dataset  (one row per scenario, with labels)
STEP 5  Train XGBoost      (4 models) and print the results

Run:   python simple_fault_project.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

# =====================================================================
# SETTINGS  (change these if you want)
# =====================================================================
EXCEL_FILE = "IEEE33_Fault_Dataset_Plan_with_ETAP_SC_1.xlsx"
QUICK_TEST = False      # True = small dataset, runs in about a minute
USE_NOISE = True        # True = add measurement noise (more realistic)
DO_TUNING = False       # True = try 9 hyperparameter combinations per model (slower)
rng = np.random.default_rng(42)      # fixed seed -> same results every run

# =====================================================================
# STEP 1: NETWORK DATA
# =====================================================================
V_LL = 12660.0                        # line-to-line voltage (V)
V_PHASE = V_LL / np.sqrt(3)           # phase voltage (V)
S_BASE = 100e6                        # base power (VA) = 100 MVA
Z_BASE = V_LL ** 2 / S_BASE           # base impedance (ohm) = 1.6028
I_BASE = S_BASE / (np.sqrt(3) * V_LL) # base current (A) = 4560
a = np.exp(2j * np.pi / 3)            # operator a = 1 at 120 degrees

# Source (grid): 250 MVA, X/R = 10  ->  impedance in per-unit
GRID_MVA, XR = 250, 10
Z_source = (100 / GRID_MVA) * (1 + 1j * XR) / np.sqrt(1 + XR ** 2)

# Generators (DG) and motors: subtransient / zero-sequence reactances (per-unit on own MVA)
DG_X1, DG_X0 = 0.19, 0.07
MOTOR_X = 0.20
DG_SIZE_MW = {25: 0.901, 30: 1.435}                       # bus -> MW
DG_CASES = {"DG0": [], "DG1": [25], "DG2": [30], "DG3": [25, 30]}

# --- lines (from the ETAP load-flow sheet, reconfigured network) ---
lines = pd.read_excel(EXCEL_FILE, sheet_name="LF_Branches")
lines = lines[lines["Case_ID"] == "N0001"]
from_bus = lines["From bus"].astype(int).values - 1      # -1: Python counts from 0
to_bus = lines["To bus"].astype(int).values - 1
R_ohm = lines["R (ohm)"].astype(float).values
X_ohm = lines["X (ohm)"].astype(float).values
n_lines = len(lines)

Z1_line = (R_ohm + 1j * X_ohm) / Z_BASE                  # positive-sequence impedance (pu)
Z0_line = 3 * Z1_line                                    # zero sequence = 3 x positive (report)
Z0_line[0] = (0.04544 + 0.08951j) / Z_BASE               # cable 1 uses ETAP library value

# current rating of each line (first 6 lines are cables 1-6 = 404 A, others 199 A)
rating_A = np.array([404.0] * 6 + [199.0] * (n_lines - 6))

# --- loads at 100 % (from the plan workbook) ---
loads = pd.read_excel(EXCEL_FILE, sheet_name="Fault_Locations")
loads = loads[pd.to_numeric(loads["Bus"], errors="coerce").notna()]
P_load = np.zeros(33)   # MW
Q_load = np.zeros(33)   # Mvar
for _, row in loads.iterrows():
    P_load[int(row["Bus"]) - 1] = row["P load (kW)"] / 1000
    Q_load[int(row["Bus"]) - 1] = row["Q load (kvar)"] / 1000


def make_ybus(line_impedances):
    """Admittance matrix of the network (33 x 33) from a list of line impedances."""
    Y = np.zeros((33, 33), complex)
    for k in range(n_lines):
        f, t = from_bus[k], to_bus[k]
        y = 1 / line_impedances[k]
        Y[f, f] += y
        Y[t, t] += y
        Y[f, t] -= y
        Y[t, f] -= y
    return Y


Y_lines = make_ybus(Z1_line)          # same for every scenario, so compute once


# =====================================================================
# STEP 2: LOAD FLOW  (normal operation)
# =====================================================================
def load_flow(load_percent, dg_buses, scatter):
    """Voltages (pu), head current (pu) and a few results for one operating point.
    80 % of each load is constant power, 20 % is constant impedance (as in ETAP)."""
    P = P_load * load_percent / 100 * scatter / 100       # per-unit (100 MVA base)
    Q = Q_load * load_percent / 100 * scatter / 100

    P_gen = np.zeros(33)                                   # DG power injected (pu)
    for b in dg_buses:
        P_gen[b - 1] = DG_SIZE_MW[b] / 100

    # constant-impedance part (20 %) goes into the admittance matrix
    Y = Y_lines + np.diag(0.2 * (P - 1j * Q))
    Y_nn = Y[1:, 1:]                                       # without the slack bus (bus 1)
    Y_n1 = Y[1:, 0]                                        # coupling to the slack bus
    # constant-power part (80 %) is a power injection
    S = P_gen - 0.8 * (P + 1j * Q)

    V = np.ones(32, complex)                               # start guess: 1.0 pu everywhere
    Y_inv = np.linalg.inv(Y_nn)
    converged = False
    for _ in range(100):                                   # repeat until voltages stop changing
        I = np.conj(S[1:] / V)                             # current injected at each bus
        V_new = Y_inv @ (I - Y_n1 * 1.0)                   # slack bus voltage = 1.0 pu
        if np.max(np.abs(V_new - V)) < 1e-9:
            converged = True
        V = V_new
        if converged:
            break
    V = np.concatenate([[1.0 + 0j], V])                    # add bus 1 back
    if np.min(np.abs(V)) < 0.5:
        converged = False                                  # voltage collapse

    I_line = (V[from_bus] - V[to_bus]) / Z1_line           # current in every line (pu)
    I_head = I_line[0]                                     # line 1 = feeder head
    S_head = V[0] * np.conj(I_head) * 100000               # kVA leaving the substation
    return dict(V=V, I_head=I_head, P_head=S_head.real, Q_head=S_head.imag,
                loading=np.max(np.abs(I_line) * I_BASE / rating_A) * 100,
                losses_kW=np.sum(np.abs(I_line) ** 2 * Z1_line.real) * 100000,
                converged=converged)


# =====================================================================
# STEP 3: SHORT CIRCUIT
# =====================================================================
def make_zbus(load_percent, dg_buses):
    """Impedance matrices seen during a fault: Zbus1 (positive = negative) and Zbus0 (zero)."""
    Y1 = make_ybus(Z1_line)
    Y0 = make_ybus(Z0_line)
    Y1[0, 0] += 1 / Z_source                               # grid at bus 1
    Y0[0, 0] += 1 / Z_source
    for bus in range(2, 34):                               # motors feed the fault (positive seq. only)
        motor_MVA = 0.8 * np.hypot(P_load[bus - 1], Q_load[bus - 1]) * load_percent / 100
        if motor_MVA > 0:
            Y1[bus - 1, bus - 1] += 1 / (1j * MOTOR_X * 100 / motor_MVA)
    for b in dg_buses:                                     # generators feed the fault
        Y1[b - 1, b - 1] += 1 / (1j * DG_X1 * 100 / DG_SIZE_MW[b])
        Y0[b - 1, b - 1] += 1 / (1j * DG_X0 * 100 / DG_SIZE_MW[b])
    return np.linalg.inv(Y1), np.linalg.inv(Y0)            # inverse of Y = Z matrix


# fault name -> (basic fault type, how many phases to rotate)
FAULTS = {"SLG-A": ("SLG", 0), "SLG-B": ("SLG", 1), "SLG-C": ("SLG", 2),
          "LL-BC": ("LL", 0), "LL-CA": ("LL", 1), "LL-AB": ("LL", 2),
          "LLG-BC": ("LLG", 0), "LLG-CA": ("LLG", 1), "LLG-AB": ("LLG", 2),
          "LLL": ("LLL", 0), "HIF": ("SLG", 0)}


def sequence_currents(kind, Z1, Z0, Rf):
    """I0, I1, I2 for a fault with Thevenin impedances Z1 (= Z2), Z0 and fault resistance Rf.
    E = 1.0 pu is the pre-fault voltage (ANSI method used by ETAP)."""
    E = 1.0
    Z2 = Z1
    if kind == "LLL":
        I1 = E / (Z1 + Rf)
        return 0, I1, 0
    if kind == "SLG":
        I = E / (Z1 + Z2 + Z0 + 3 * Rf)
        return I, I, I
    if kind == "LL":
        I1 = E / (Z1 + Z2 + Rf)
        return 0, I1, -I1
    if kind == "LLG":
        Zg = Z0 + 3 * Rf
        I1 = E / (Z1 + Z2 * Zg / (Z2 + Zg))
        return -I1 * Z2 / (Z2 + Zg), I1, -I1 * Zg / (Z2 + Zg)


def to_phases(x0, x1, x2):
    """Symmetrical components -> phases A, B, C."""
    return np.array([x0 + x1 + x2, x0 + a ** 2 * x1 + a * x2, x0 + a * x1 + a ** 2 * x2])


def to_sequence(abc):
    """Phases A, B, C -> symmetrical components (0, 1, 2)."""
    A, B, C = abc
    return (A + B + C) / 3, (A + a * B + a ** 2 * C) / 3, (A + a ** 2 * B + a * C) / 3


def simulate_fault(fault_name, bus, Rf_ohm, lf, Zbus1, Zbus0):
    """Phase voltages at all buses (3 x 33) and phase currents at the feeder head (3)."""
    kind, shift = FAULTS[fault_name]
    f = bus - 1
    I0, I1, I2 = sequence_currents(kind, Zbus1[f, f], Zbus0[f, f], Rf_ohm / Z_BASE)

    # the fault current changes every bus voltage by  -Z(bus,fault) x I
    V1 = lf["V"] - Zbus1[:, f] * I1          # positive sequence (starts from pre-fault voltage)
    V2 = -Zbus1[:, f] * I2                   # negative sequence (starts from zero)
    V0 = -Zbus0[:, f] * I0                   # zero sequence (starts from zero)

    # feeder head current = pre-fault current + change caused by the fault
    I1_head = lf["I_head"] + (V1[0] - V1[1] - (lf["V"][0] - lf["V"][1])) / Z1_line[0]
    I2_head = (V2[0] - V2[1]) / Z1_line[0]
    I0_head = (V0[0] - V0[1]) / Z0_line[0]

    I_head = to_phases(I0_head, I1_head, I2_head)
    V_bus = np.array([to_phases(V0[k], V1[k], V2[k]) for k in range(33)]).T   # 3 x 33
    return np.roll(V_bus, shift, axis=0), np.roll(I_head, shift)               # rotate phases


def healthy_state(lf):
    """Normal operation: balanced three-phase voltages and current."""
    V_bus = np.array([lf["V"], a ** 2 * lf["V"], a * lf["V"]])
    I_head = lf["I_head"] * np.array([1, a ** 2, a])
    return V_bus, I_head


# =====================================================================
# STEP 4: BUILD THE DATASET
# =====================================================================
def add_noise(x, size):
    """Measurement error: random change in magnitude (size) and a tiny angle error."""
    if not USE_NOISE:
        return x
    return x * (1 + size * rng.standard_normal(x.shape)) * np.exp(1j * 0.005 * rng.standard_normal(x.shape))


def make_row(V_bus, I_head, lf, load_percent, dg_buses):
    """Turn one simulated state into one row of features (what the relay / SCADA would see)."""
    V_bus = add_noise(V_bus, 0.003)                  # 0.3 % voltage error
    I_head = add_noise(I_head, 0.01)                 # 1 % current error
    V_head = V_bus[:, 0]                             # bus 1 = feeder head

    I0, I1, I2 = [abs(x) * I_BASE for x in to_sequence(I_head)]      # amps
    V0, V1, V2 = [abs(x) for x in to_sequence(V_head)]               # pu
    S = np.sum(V_head * V_PHASE * np.conj(I_head * I_BASE)) / 1000   # kVA
    V_min_per_bus = np.abs(V_bus).min(axis=0)        # lowest phase voltage at each bus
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
    """Safe or Stressed (rule from Section 4.5 of the report)."""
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
        Zbus1, Zbus0 = make_zbus(load, dg_buses)      # depends only on load and DG case
        for bus in buses:
            # ten fault types with the normal resistances, plus HIF (SLG-A with 100/250/500 ohm)
            cases = [(name, rf) for name in fault_names for rf in resistances]
            cases += [("HIF", rf) for rf in (100, 250, 500)]
            for name, rf in cases:
                scatter = 1 + 0.10 * (2 * rng.random(33) - 1)        # loads vary +/-10 % per bus
                lf = load_flow(load, dg_buses, scatter)
                if not lf["converged"]:
                    continue
                V_bus, I_head = simulate_fault(name, bus, rf, lf, Zbus1, Zbus0)
                row = make_row(V_bus, I_head, lf, load, dg_buses)
                row.update(Fault_Bus=bus, Rf=rf, Label_Detect="Fault", Label_Type=name,
                           Label_Location=bus, Label_State="Fault")
                rows.append(row)

# ---- normal and stressed (no fault) scenarios ----
repeats = 3 if QUICK_TEST else 15
for dg_name, dg_buses in DG_CASES.items():
    for dg_on in ([True] if dg_name == "DG0" else [True, False]):      # DG on or tripped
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
# STEP 5: TRAIN XGBOOST
# =====================================================================
# inputs the model may use (the answers - fault type, bus, Rf - are NOT inputs)
features = [c for c in data.columns
            if c not in ["Fault_Bus", "Rf", "Label_Detect", "Label_Type",
                         "Label_Location", "Label_State"]]

# split: 70 % train, 15 % validation, 15 % test (same proportions of every fault type in each)
group = np.where(data["Label_Type"] == "None", "None-" + data["Label_State"], data["Label_Type"])
train_idx, rest_idx = train_test_split(np.arange(len(data)), test_size=0.30, random_state=42, stratify=group)
val_idx, test_idx = train_test_split(rest_idx, test_size=0.50, random_state=42, stratify=group[rest_idx])

# the four tasks: name -> (label column, use faults only?)
tasks = {"detect": ("Label_Detect", False), "type": ("Label_Type", False),
         "location": ("Label_Location", True), "state": ("Label_State", False)}

# Table 5.1 values chosen in the report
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

    encoder = LabelEncoder().fit(d[label_col].astype(str))              # words -> numbers 0,1,2...
    y_all = pd.Series(encoder.transform(data.loc[keep, label_col].astype(str)), index=keep)
    X = data[features]
    weights = compute_sample_weight("balanced", y_all[tr])             # rare classes count more

    # (optional) tuning: try a few depths and learning rates, keep the best on validation data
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

    # final test (used only once)
    pred = model.predict(X.loc[te])
    truth = y_all[te].values
    acc = accuracy_score(truth, pred) * 100
    f1 = f1_score(truth, pred, average="macro")
    line = f"accuracy {acc:.2f} %   F1 (macro) {f1:.3f}"

    fnr = None
    if task in ("detect", "state"):                                    # false negative ratio for "Fault"
        fault_code = list(encoder.classes_).index("Fault")
        real = truth == fault_code
        fnr = np.mean(pred[real] != fault_code) * 100
        line += f"   FNR {fnr:.2f} %"
    print(line)
    if task in ("detect", "state"):
        cm = confusion_matrix(truth, pred)
        print(pd.DataFrame(cm, index=encoder.classes_, columns=encoder.classes_).to_string(), "\n")

    model.save_model(f"xgb_{task}.json")                              # save for the dashboard
    results.append(dict(Task=task, Accuracy_pct=round(acc, 2),
                        FNR_pct=None if fnr is None else round(fnr, 2), F1=round(f1, 3)))

print("\nSUMMARY (Table 5.2):")
print(pd.DataFrame(results).to_string(index=False))
