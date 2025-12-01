import math
import pickle
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.preprocessing import StandardScaler

# ----------------- MODEL WRAPPER -----------------

class OptimalSpeed:
    def __init__(
        self,
        density_model_path,
        reg_bhawarkua_path,
        reg_vijaynagar_path,
        cycle_bhawarkua_path,
        cycle_vijaynagar_path,
    ):
        with open(density_model_path, "rb") as f:
            self.density_model = pickle.load(f)

        with open(reg_bhawarkua_path, "rb") as f:
            self.regression_model1 = pickle.load(f)

        with open(reg_vijaynagar_path, "rb") as f:
            self.regression_model2 = pickle.load(f)

        with open(cycle_bhawarkua_path, "rb") as f:
            self.cycletime_model1 = pickle.load(f)

        with open(cycle_vijaynagar_path, "rb") as f:
            self.cycletime_model2 = pickle.load(f)

        self.scaler = StandardScaler()

    def calculate_density(self, X):
        return self.density_model.predict(X)

    def calculate_prob_peak(self, X, square):
        models = {
            "Bhawarkua": self.regression_model1,
            "Vijaynagar": self.regression_model2,
        }

        if square not in models:
            raise ValueError(f"Unknown square: {square}")

        return models[square].predict_proba(X)


    def calculate_cycletime(self, X, square):
        if square == "Bhawarkua":
            return self.cycletime_model1.predict(X)
        elif square == "Vijaynagar":
            return self.cycletime_model2.predict(X)
        else:
            raise ValueError("Unknown square")

    @staticmethod
    def density_to_code(total):
        if total <= 400:
            return 0
        elif total <= 700:
            return 1
        elif total <= 900:
            return 2
        else:
            return 3
        
# ---------- Load all ML models once ----------
DENSITY_MODEL_PATH = "ML_Density_prediction_for_speed1.pkl"
REG_BHAWAR_PATH    = "Regression_model_Bhawarkua.pkl"
REG_VIJAY_PATH     = "Regression_model_Vijay_nagar.pkl"
CYCLE_BHAWAR_PATH  = "FINAL_CYCLE_TIME_Bhawarkua_prob_peak.pkl"
CYCLE_VIJAY_PATH   = "FINAL_CYCLE_TIME_Vijay_nagar_prob_peak.pkl"

o = OptimalSpeed(
    DENSITY_MODEL_PATH,
    REG_BHAWAR_PATH,
    REG_VIJAY_PATH,
    CYCLE_BHAWAR_PATH,
    CYCLE_VIJAY_PATH,
)


# ----------------- HELPER FUNCTIONS (PCU, SATURATION, SPEED) -----------------

VEH_CFG = {
    "Bike":  {"pcu": 0.5, "pct": 0.70, "size": 2},
    "Car":   {"pcu": 1.0, "pct": 0.25, "size": 5},
    "Bus":   {"pcu": 2.2, "pct": 0.04, "size": 11},
    "Truck": {"pcu": 3.5, "pct": 0.01, "size": 8},
}

def direction_pcu_and_avgsize(total_count, veh_cfg=VEH_CFG):
    total_pcu = 0
    numerator = 0
    for _, info in veh_cfg.items():
        count = total_count * info["pct"]
        total_pcu += count * info["pcu"]
        numerator += count * info["size"]
    avg_size = numerator / total_pcu if total_pcu > 0 else 0
    return total_pcu, avg_size

ACCEL = 2
VEH_PER_ROW = 6

def generate_rowwise_speed_table(avg_size, total_vehicles, base_distance=110):
    num_rows = math.ceil(total_vehicles / VEH_PER_ROW)
    rows, distances, times, speeds = [], [], [], []
    for i in range(num_rows):
        row_num = i + 1
        distance = base_distance + i * (avg_size or 0)
        t = math.sqrt(2 * distance / ACCEL)
        v = ACCEL * t
        rows.append(row_num)
        distances.append(round(distance, 2))
        times.append(round(t, 2))
        speeds.append(round(v, 2))
    return pd.DataFrame(
        {"Row": rows, "Distance (m)": distances, "Time (sec)": times, "Speed (m/s)": speeds}
    )

def calculate_headway(table, avg_size):
    speeds = table["Speed (m/s)"]
    h_list = []
    extra = avg_size + 2
    for v in speeds:
        if v > 0:
            h = (1.2 * v + extra) / v
            h_list.append(h)
    if not h_list:
        return 0
    h_new = sum(h_list) / len(h_list)
    return 3600 / h_new

def recommend_speed(d, red_current, cycle_time, vf, k, kj=130):
    if red_current <= 0:
        return None
    S1 = d / red_current
    #S2 = vf * math.exp(-k * density)
    S2 = vf * math.exp(-(k / kj))
    if S1 < S2:
        return S1
    t_next_cycle_green = red_current + cycle_time
    S1_new = d / t_next_cycle_green
    return S1_new

def make_input(hour, minute, location, direction, is_weekend, peak_cluster):
    """
    density model ke feature order ke hisaab se input vector banata hai:
    ['hour','minutes','hour_sin','hour_cos','minute_sin','minute_cos',
     'is_weekend','Location_Phooti Khothi','Location_Rajwada',
     'Location_Vijay Nagar','peak_cluster',
     'direction_Phase_N_to_S','direction_Phase_S_to_N','direction_Phase_W_to_E']
    """

    # time features
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    minute_sin = np.sin(2 * np.pi * minute / 60)
    minute_cos = np.cos(2 * np.pi * minute / 60)

    # weekend
    is_weekend_val = 1 if is_weekend else 0

    # location one-hot
    loc_phooti = 0
    loc_rajwada = 0
    loc_vijay = 0

    if location == "Phooti Khothi":
        loc_phooti = 1
    elif location == "Rajwada":
        loc_rajwada = 1
    elif location == "Vijay Nagar":
        loc_vijay = 1
    # Bhawarkua -> tino 0 hi rahenge

    # direction one-hot
    dir_ns = 0
    dir_sn = 0
    dir_we = 0

    if direction == "N->S":
        dir_ns = 1
    elif direction == "S->N":
        dir_sn = 1
    elif direction == "W->E":
        dir_we = 1
    # E->W -> tino 0 hi rahenge (jaise tere q9..q12 me)

    arr = np.array([
        float(hour),          # hour
        float(minute),        # minutes
        hour_sin,             # hour_sin
        hour_cos,             # hour_cos
        minute_sin,           # minute_sin
        minute_cos,           # minute_cos
        float(is_weekend_val),# is_weekend
        float(loc_phooti),    # Location_Phooti Khothi
        float(loc_rajwada),   # Location_Rajwada
        float(loc_vijay),     # Location_Vijay Nagar
        float(peak_cluster),  # peak_cluster
        float(dir_ns),        # direction_Phase_N_to_S
        float(dir_sn),        # direction_Phase_S_to_N
        float(dir_we),        # direction_Phase_W_to_E
    ]).reshape(1, -1)

    return arr

Q_ns = []
Q_sn = []
Q_ew = []
Q_we = []

def one_hour_density_for_square(o, hour, location, is_weekend, peak_cluster):
    """
    Given: hour, location, is_weekend, peak_cluster
    Returns: A1..A4 = 1-hour densities for N-S, S-N, E-W, W-E
    15-15 min intervals: minutes = [0, 15, 30, 45]
    """

    times = [0, 15, 30, 45]

    # ---------- N->S ----------
    for m in times:
        x = make_input(
            hour=hour,
            minute=m,
            location=location,
            direction="N->S",
            is_weekend=is_weekend,
            peak_cluster=peak_cluster,
        )
        q = o.calculate_density(x)  # model prediction
        Q_ns.append(q[0])
    A1 = float(sum(Q_ns))

    # ---------- S->N ----------
    for m in times:
        x = make_input(
            hour=hour,
            minute=m,
            location=location,
            direction="S->N",
            is_weekend=is_weekend,
            peak_cluster=peak_cluster,
        )
        q = o.calculate_density(x)
        Q_sn.append(q[0])
    A2 = float(sum(Q_sn))

    # ---------- E->W ----------
    for m in times:
        x = make_input(
            hour=hour,
            minute=m,
            location=location,
            direction="E->W",
            is_weekend=is_weekend,
            peak_cluster=peak_cluster,
        )
        q = o.calculate_density(x)
        Q_ew.append(q[0])
    A3 = float(sum(Q_ew))

    # ---------- W->E ----------
    for m in times:
        x = make_input(
            hour=hour,
            minute=m,
            location=location,
            direction="W->E",
            is_weekend=is_weekend,
            peak_cluster=peak_cluster,
        )
        q = o.calculate_density(x)
        Q_we.append(q[0])
    A4 = float(sum(Q_we))

    return A1, A2, A3, A4
# ----------------- STREAMLIT APP -----------------

# ----------------- STREAMLIT UI -----------------

st.set_page_config("Optimal Speed & Signal", layout="wide")
st.title("Optimal Speed & Signal Time Calculator")

# --------- Sidebar: common inputs ----------

st.sidebar.header("Common inputs")

timestamp = st.sidebar.time_input("Time (HH:MM)")
direction = st.sidebar.selectbox(
    "Direction (approach of interest)",
    ["N->S", "S->N", "E->W", "W->E"]
)

is_weekend_flag = st.sidebar.selectbox(
    "Is weekend?",
    [0, 1],  # 0 = weekday, 1 = weekend
    format_func=lambda x: "Weekend" if x == 1 else "Weekday",
)

# peak_cluster for density model (abhi manual, tu chahe to fix bhi kar sakta hai)
peak_cluster = st.sidebar.number_input("Peak cluster (0/1/2..)", value=1, step=1)

st.sidebar.header("Square locations")
square1_loc = st.sidebar.selectbox(
    "Square 1 location",
    ["Bhawarkua","Vijaynagar"],
    index=0,
)
square2_loc = st.sidebar.selectbox(
    "Square 2 location",
    ["Bhawarkua","Vijaynagar"],
    index=1,
)

st.sidebar.header("Underwood parameters (Square 2)")
#vf_kmph = st.sidebar.number_input("Free-flow speed vf (km/h)", 10.0, 120.0, 60.0)
#k_param = st.sidebar.number_input("k (1/pcu/km)", 0.01, 1.0, 0.12)
#distance_to_stopline = st.sidebar.number_input("Distance to stop-line (m)", 50.0, 1000.0, 700.0)

st.sidebar.header("Fixed signal parameters (Square 2)")
amber_per_phase = st.sidebar.number_input("Amber per phase (s)", 0.0, 10.0, 3.0)
lost_per_phase = st.sidebar.number_input("Lost time per phase (s)", 0.0, 10.0, 1.0)
num_phases = 4

run_button = st.sidebar.button("Compute")

# ----------------- Main logic -----------------

if run_button:
    if timestamp is None:
        st.error("Time select kar pehle.")
    else:
        hour = timestamp.hour
        minute = timestamp.minute

        # ---------------- SQUARE 1 ----------------
        st.subheader(f"Square 1 – {square1_loc}")

        # given time + selected direction pe single-slot density
        x_sq1 = make_input(
            hour=hour,
            minute=minute,
            location=square1_loc,
            direction=direction,
            is_weekend=is_weekend_flag,
            peak_cluster=peak_cluster,
        )
        density_1 = o.calculate_density(x_sq1)[0]

        st.write(
            f"Density at time {hour:02d}:{minute:02d} for direction {direction} "
            f"at {square1_loc} is {density_1:.2f}"
        )

        st.markdown("---")

        # ---------------- SQUARE 2 (full pipeline) ----------------
        st.subheader(f"Square 2 – {square2_loc}")

        # 1) 1-hour densities per phase (A1..A4) from 4×15-min intervals
        A1, A2, A3, A4 = one_hour_density_for_square(
            o,
            hour=hour,
            location=square2_loc,
            is_weekend=is_weekend_flag,
            peak_cluster=peak_cluster,
        )

        st.write(
            f"1-hour densities from {hour:02d}:00 for {square2_loc}: "
            f"N->S={A1:.2f}, S->N={A2:.2f}, E->W={A3:.2f}, W->E={A4:.2f}"
        )

        # 2) PCU + avg size per phase
        PCU_Phase_N_to_S, Avg_size_N_S = direction_pcu_and_avgsize(A1)
        PCU_Phase_S_to_N, Avg_size_S_N = direction_pcu_and_avgsize(A2)
        PCU_Phase_E_to_W, Avg_size_E_W = direction_pcu_and_avgsize(A3)
        PCU_Phase_W_to_E, Avg_size_W_E = direction_pcu_and_avgsize(A4)

        Total_density_estimated_in_PCU = (
            PCU_Phase_N_to_S
            + PCU_Phase_S_to_N
            + PCU_Phase_E_to_W
            + PCU_Phase_W_to_E
        )

        # 3) saturation flows
        sat_list = []
        for total_pcu, avg_size in [
            (PCU_Phase_N_to_S, Avg_size_N_S),
            (PCU_Phase_S_to_N, Avg_size_S_N),
            (PCU_Phase_E_to_W, Avg_size_E_W),
            (PCU_Phase_W_to_E, Avg_size_W_E),
        ]:
            table = generate_rowwise_speed_table(avg_size, total_pcu)
            sat_list.append(calculate_headway(table, avg_size))

        (
            Saturation_N_to_S,
            Saturation_S_to_N,
            Saturation_E_to_W,
            Saturation_W_to_E,
        ) = sat_list

        # 4) Y
        A_ratio = PCU_Phase_N_to_S / Saturation_N_to_S
        B_ratio = PCU_Phase_S_to_N / Saturation_S_to_N
        C_ratio = PCU_Phase_E_to_W / Saturation_E_to_W
        D_ratio = PCU_Phase_W_to_E / Saturation_W_to_E
        Y = A_ratio + B_ratio + C_ratio + D_ratio

        # 5) prob_peak features
        Total_density = A1 + A2 + A3 + A4
        Traffic_code = OptimalSpeed.density_to_code(Total_density)

        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        minute_sin = np.sin(2 * np.pi * minute / 60)
        minute_cos = np.cos(2 * np.pi * minute / 60)

        arr_prob = np.array(
            [
                hour,
                minute,
                hour_sin,
                hour_cos,
                minute_sin,
                minute_cos,
                Total_density,
                is_weekend_flag,
                Traffic_code,
            ]
        ).reshape(1, -1)

        probpeakhour = o.calculate_prob_peak(arr_prob, square2_loc)
        prob_peak_value = float(probpeakhour[0][1])

        # 6) cycle time model input
        Total_density_estimated = float(A1 + A2 + A3 + A4)

        arr_cycle = np.array(
            [
                Total_density_estimated,
                A1,
                A2,
                A3,
                A4,
                PCU_Phase_N_to_S,
                PCU_Phase_S_to_N,
                PCU_Phase_E_to_W,
                PCU_Phase_W_to_E,
                Total_density_estimated_in_PCU,
                Saturation_N_to_S,
                Saturation_S_to_N,
                Saturation_E_to_W,
                Saturation_W_to_E,
                Y,
                prob_peak_value,
                Traffic_code,
            ]
        ).reshape(1, -1)

        cycle_time = float(o.calculate_cycletime(arr_cycle, square2_loc)[0])
        cycle_time = round(cycle_time, -1)

        st.write(f"Cycle time is {cycle_time:.1f} s")

        # 7) red time for selected direction (direction variable)
        A_i = amber_per_phase * num_phases
        L_i = lost_per_phase * num_phases
        G_eff = cycle_time - (A_i + L_i)

        total_pcu_all = (
            PCU_Phase_N_to_S
            + PCU_Phase_S_to_N
            + PCU_Phase_E_to_W
            + PCU_Phase_W_to_E
        )

        def phase_green_red(phase_pcu):
            G_phase = (phase_pcu / total_pcu_all) * G_eff
            R_phase = cycle_time - (G_phase + amber_per_phase)
            return G_phase, R_phase

        G_ns, R_ns = phase_green_red(PCU_Phase_N_to_S)
        G_sn, R_sn = phase_green_red(PCU_Phase_S_to_N)
        G_ew, R_ew = phase_green_red(PCU_Phase_E_to_W)
        G_we, R_we = phase_green_red(PCU_Phase_W_to_E)

        #
                # ---- 8) Select red time for chosen direction ----

        if direction == "N->S":
            red_current = R_ns
        elif direction == "S->N":
            red_current = R_sn
        elif direction == "E->W":
            red_current = R_ew
        elif direction == "W->E":
            red_current = R_we
        else:
            red_current = R_ns  # fallback

        st.write(f"Red time for direction {direction} is {red_current:.1f} s")

        # ---- 9) Recommended speed using Underwood model ----

        # vf_kmph ko m/s me convert
        #vf_mps = vf_kmph / 3.6

        # density ka level jo tu Underwood me use karega
        # Simple option: Square 2 ka total 1-hour density per approach ka average
        #density_for_speed = Total_density_estimated / 4.0  # ya jo bhi calibration hai

        speed_mps = recommend_speed(
            d=700,
            red_current=red_current,
            cycle_time=cycle_time,
            vf=16.67,
            k=Q_ns[0],
            kj=130,
        )

        if speed_mps is None:
            st.write("Recommended speed calculate nahi ho paayi (red time <= 0).")
        else:
            speed_kmph = speed_mps * 3.6
            st.write(f"Recommended speed for direction {direction} is {speed_kmph:.2f} km/h")
