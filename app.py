import io
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.optimize import linprog

st.set_page_config(
    page_title="Smart Electricity Optimization",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1450px;}
.hero {padding: 1.25rem 1.5rem; border-radius: 14px; background: linear-gradient(115deg,#10243a,#1d5266); color: white; margin-bottom: 1rem;}
.hero h1 {margin:0; color:white; font-size:2rem;}
.hero p {margin:.45rem 0 0 0; color:#e1edf3;}
.small-note {font-size:.88rem; color: #64748b;}
.metric-card {border:1px solid rgba(128,128,128,.25); border-radius:12px; padding:12px 15px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>⚡ Smart Electricity Consumption Optimization System</h1>
  <p>Allocate flexible household electricity demand across tariff periods to minimize the daily electricity cost.</p>
</div>
""", unsafe_allow_html=True)

SAMPLE_APPLIANCES = pd.DataFrame([
    {"Appliance": "Water pump", "Daily energy (kWh)": 1.5},
    {"Appliance": "Electric geyser", "Daily energy (kWh)": 2.0},
    {"Appliance": "Air conditioner", "Daily energy (kWh)": 3.0},
])
SAMPLE_PERIODS = pd.DataFrame([
    {"Period": "Off-peak", "Tariff (Rs/kWh)": 20.0, "Maximum energy (kWh)": 3.0},
    {"Period": "Shoulder", "Tariff (Rs/kWh)": 35.0, "Maximum energy (kWh)": 2.0},
    {"Period": "Peak", "Tariff (Rs/kWh)": 50.0, "Maximum energy (kWh)": 2.0},
])

def baseline_schedule(demand, capacities, tariffs):
    """Construct a feasible high-cost baseline by filling most expensive periods first."""
    n, m = len(demand), len(capacities)
    remaining_capacity = capacities.astype(float).copy()
    allocation = np.zeros((n, m), dtype=float)
    order = np.argsort(-tariffs)
    for i, need in enumerate(demand):
        left = float(need)
        for j in order:
            take = min(left, remaining_capacity[j])
            allocation[i, j] = take
            remaining_capacity[j] -= take
            left -= take
            if left <= 1e-9:
                break
        if left > 1e-7:
            return None
    return allocation

def solve_lp(appliances, periods):
    names = appliances["Appliance"].astype(str).tolist()
    period_names = periods["Period"].astype(str).tolist()
    demand = appliances["Daily energy (kWh)"].to_numpy(dtype=float)
    tariffs = periods["Tariff (Rs/kWh)"].to_numpy(dtype=float)
    capacities = periods["Maximum energy (kWh)"].to_numpy(dtype=float)
    n, m = len(names), len(period_names)

    c = np.tile(tariffs, n)
    A_eq, b_eq = [], []
    for i in range(n):
        row = np.zeros(n * m)
        row[i*m:(i+1)*m] = 1
        A_eq.append(row)
        b_eq.append(demand[i])

    A_ub, b_ub = [], []
    for j in range(m):
        row = np.zeros(n * m)
        row[j::m] = 1
        A_ub.append(row)
        b_ub.append(capacities[j])

    result = linprog(
        c,
        A_ub=np.array(A_ub), b_ub=np.array(b_ub),
        A_eq=np.array(A_eq), b_eq=np.array(b_eq),
        bounds=(0, None), method="highs"
    )
    if not result.success:
        return None, result.message, None
    matrix = result.x.reshape(n, m)
    return matrix, "Optimal solution found.", result

def money(value):
    return f"Rs. {value:,.2f}"

with st.sidebar:
    st.header("Control panel")
    data_mode = st.radio("Choose data mode", ["Live demonstration data", "Custom household inputs"])
    st.caption("You can edit all appliance, tariff and capacity values in either mode.")
    st.divider()
    st.markdown("**Model assumptions**")
    st.caption("Continuous linear allocation: an appliance's daily energy can be divided among tariff periods. This is a simplified planning model, not an automatic device controller.")

if data_mode == "Live demonstration data":
    appliance_default = SAMPLE_APPLIANCES.copy()
    period_default = SAMPLE_PERIODS.copy()
else:
    appliance_default = pd.DataFrame([
        {"Appliance": "Refrigerator", "Daily energy (kWh)": 1.2},
        {"Appliance": "Washing machine", "Daily energy (kWh)": 0.8},
        {"Appliance": "Water heater", "Daily energy (kWh)": 2.0},
    ])
    period_default = SAMPLE_PERIODS.copy()

tab_setup, tab_results, tab_experiment, tab_model, tab_guide = st.tabs([
    "1. Household Setup", "2. Optimization Results", "3. What-if Experiments",
    "4. Mathematical Model", "5. Demonstration Guide"
])

with tab_setup:
    st.subheader("Define household energy requirements")
    st.write("Enter the daily energy requirement for each appliance. Use only flexible or schedulable energy in this simplified model.")
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**Appliances**")
        appliances = st.data_editor(
            appliance_default,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key=f"appliances_{data_mode}",
            column_config={
                "Appliance": st.column_config.TextColumn("Appliance", required=True),
                "Daily energy (kWh)": st.column_config.NumberColumn("Daily energy (kWh)", min_value=0.0, step=0.1, format="%.2f", required=True),
            },
        )
    with right:
        st.markdown("**Tariff periods and capacity limits**")
        periods = st.data_editor(
            period_default,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key=f"periods_{data_mode}",
            column_config={
                "Period": st.column_config.TextColumn("Tariff period", required=True),
                "Tariff (Rs/kWh)": st.column_config.NumberColumn("Tariff (Rs/kWh)", min_value=0.0, step=1.0, format="%.2f", required=True),
                "Maximum energy (kWh)": st.column_config.NumberColumn("Maximum energy (kWh)", min_value=0.0, step=0.1, format="%.2f", required=True),
            },
        )
    total_demand = float(appliances["Daily energy (kWh)"].fillna(0).sum()) if not appliances.empty else 0
    total_capacity = float(periods["Maximum energy (kWh)"].fillna(0).sum()) if not periods.empty else 0
    k1, k2, k3 = st.columns(3)
    k1.metric("Total daily demand", f"{total_demand:.2f} kWh")
    k2.metric("Total available capacity", f"{total_capacity:.2f} kWh")
    k3.metric("Capacity margin", f"{total_capacity-total_demand:.2f} kWh")
    st.caption("The total capacity must be at least as large as total demand. Individual period limits are also enforced.")
    run = st.button("⚙️ Optimize electricity consumption", type="primary", use_container_width=True)

    if run:
        valid = True
        if appliances.empty or periods.empty:
            st.error("Add at least one appliance and one tariff period.")
            valid = False
        if appliances["Appliance"].astype(str).str.strip().eq("").any() or periods["Period"].astype(str).str.strip().eq("").any():
            st.error("Names cannot be blank.")
            valid = False
        numeric_a = appliances["Daily energy (kWh)"].to_numpy(dtype=float)
        numeric_p = periods[["Tariff (Rs/kWh)", "Maximum energy (kWh)"]].to_numpy(dtype=float)
        if not np.isfinite(numeric_a).all() or not np.isfinite(numeric_p).all() or (numeric_a < 0).any() or (numeric_p < 0).any():
            st.error("All numeric inputs must be finite, non-negative numbers.")
            valid = False
        if appliances["Appliance"].astype(str).duplicated().any() or periods["Period"].astype(str).duplicated().any():
            st.error("Use unique appliance names and unique tariff-period names.")
            valid = False
        if valid:
            matrix, message, result = solve_lp(appliances, periods)
            if matrix is None:
                st.error("No feasible allocation was found. " + message)
                st.info("Check that total period capacity is sufficient and that each input is non-negative.")
                st.session_state.pop("optimization_result", None)
            else:
                base = baseline_schedule(
                    appliances["Daily energy (kWh)"].to_numpy(float),
                    periods["Maximum energy (kWh)"].to_numpy(float),
                    periods["Tariff (Rs/kWh)"].to_numpy(float),
                )
                st.session_state["optimization_result"] = {
                    "matrix": matrix, "baseline": base, "appliances": appliances.copy(),
                    "periods": periods.copy(), "objective": float(result.fun)
                }
                st.success("Optimization completed successfully. Open the Optimization Results tab.")

with tab_results:
    st.subheader("Optimal allocation and cost analysis")
    saved = st.session_state.get("optimization_result")
    if not saved:
        st.info("Set up your household and click **Optimize electricity consumption** in the Household Setup tab.")
    else:
        a, p = saved["appliances"], saved["periods"]
        opt = saved["matrix"]
        base = saved["baseline"]
        anames = a["Appliance"].astype(str).tolist()
        pnames = p["Period"].astype(str).tolist()
        tariffs = p["Tariff (Rs/kWh)"].to_numpy(float)
        demand = a["Daily energy (kWh)"].to_numpy(float)
        opt_cost = float((opt * tariffs.reshape(1, -1)).sum())
        baseline_cost = float((base * tariffs.reshape(1, -1)).sum()) if base is not None else None
        if baseline_cost is not None:
            savings = baseline_cost - opt_cost
            pct = 100*savings/baseline_cost if baseline_cost > 0 else 0
        else:
            savings, pct = None, None
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Optimized daily cost", money(opt_cost))
        c2.metric("Baseline daily cost", money(baseline_cost) if baseline_cost is not None else "N/A")
        c3.metric("Daily savings", money(savings) if savings is not None else "N/A")
        c4.metric("Cost reduction", f"{pct:.1f}%" if pct is not None else "N/A")
        allocation_df = pd.DataFrame(opt, index=anames, columns=pnames).round(3)
        allocation_df.index.name = "Appliance"
        st.markdown("**Optimal energy allocation (kWh/day)**")
        st.dataframe(allocation_df, use_container_width=True)
        period_totals = opt.sum(axis=0)
        period_summary = pd.DataFrame({
            "Period": pnames, "Energy allocated (kWh)": period_totals,
            "Capacity (kWh)": p["Maximum energy (kWh)"].to_numpy(float),
            "Tariff (Rs/kWh)": tariffs,
            "Cost (Rs)": period_totals*tariffs,
        })
        st.markdown("**Tariff-period utilization**")
        st.dataframe(period_summary.round(2), hide_index=True, use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                period_summary, x="Period", y="Energy allocated (kWh)", color="Period",
                title="Optimized energy by tariff period", text_auto=".2f"
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            if baseline_cost is not None:
                cost_df = pd.DataFrame({"Schedule": ["Baseline", "Optimized"], "Daily cost (Rs)": [baseline_cost, opt_cost]})
                fig2 = px.bar(cost_df, x="Schedule", y="Daily cost (Rs)", color="Schedule",
                              title="Baseline vs optimized daily cost", text_auto=".2f")
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("A feasible baseline schedule could not be constructed, so cost savings are not displayed.")
        long_df = allocation_df.reset_index().melt(id_vars="Appliance", var_name="Period", value_name="Energy (kWh)")
        fig3 = px.bar(long_df, x="Appliance", y="Energy (kWh)", color="Period", barmode="stack",
                      title="Appliance-wise energy allocation")
        st.plotly_chart(fig3, use_container_width=True)
        checks = []
        for i, name in enumerate(anames):
            checks.append({"Validation": f"{name}: demand met", "Status": abs(opt[i].sum()-demand[i]) < 1e-6})
        for j, name in enumerate(pnames):
            checks.append({"Validation": f"{name}: capacity respected", "Status": opt[:, j].sum() <= p["Maximum energy (kWh)"].iloc[j] + 1e-6})
        st.markdown("**Model validation**")
        for check in checks:
            if check["Status"]:
                st.success("✓ " + check["Validation"])
            else:
                st.error("✗ " + check["Validation"])
        export = allocation_df.reset_index()
        csv_bytes = export.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download allocation CSV", csv_bytes, "optimized_electricity_allocation.csv", "text/csv")
        summary = pd.DataFrame([
            {"Metric": "Optimized daily cost (Rs)", "Value": opt_cost},
            {"Metric": "Baseline daily cost (Rs)", "Value": baseline_cost},
            {"Metric": "Daily savings (Rs)", "Value": savings},
            {"Metric": "Cost reduction (%)", "Value": pct},
            {"Metric": "Total energy demand (kWh)", "Value": float(demand.sum())},
        ])
        st.download_button("⬇️ Download cost summary CSV", summary.to_csv(index=False).encode("utf-8"),
                           "electricity_cost_summary.csv", "text/csv")

with tab_experiment:
    st.subheader("What-if analysis")
    st.write("Change tariff rates or period capacities and observe how the optimal allocation and cost respond.")
    saved = st.session_state.get("optimization_result")
    if not saved:
        st.info("Run the optimizer first in Household Setup.")
    else:
        original_p = saved["periods"].copy()
        edited_p = st.data_editor(
            original_p,
            num_rows="fixed",
            use_container_width=True,
            hide_index=True,
            key="whatif_periods",
            column_config={
                "Period": st.column_config.TextColumn(disabled=True),
                "Tariff (Rs/kWh)": st.column_config.NumberColumn(min_value=0.0, step=1.0),
                "Maximum energy (kWh)": st.column_config.NumberColumn(min_value=0.0, step=0.1),
            },
        )
        if st.button("Run what-if scenario", type="primary"):
            if (edited_p[["Tariff (Rs/kWh)", "Maximum energy (kWh)"]].to_numpy(float) < 0).any():
                st.error("Tariffs and capacities cannot be negative.")
            else:
                m2, msg, res2 = solve_lp(saved["appliances"], edited_p)
                if m2 is None:
                    st.error("Scenario is infeasible: " + msg)
                else:
                    original_cost = saved["objective"]
                    new_cost = float(res2.fun)
                    st.metric("Scenario optimized daily cost", money(new_cost),
                              delta=f"{new_cost-original_cost:+,.2f} Rs vs original optimized cost",
                              delta_color="inverse")
                    compare = pd.DataFrame({
                        "Period": edited_p["Period"],
                        "Original tariff": original_p["Tariff (Rs/kWh)"],
                        "Scenario tariff": edited_p["Tariff (Rs/kWh)"],
                        "Scenario energy (kWh)": m2.sum(axis=0),
                        "Scenario capacity (kWh)": edited_p["Maximum energy (kWh)"],
                    })
                    st.dataframe(compare.round(2), hide_index=True, use_container_width=True)
                    st.caption("The comparison is against the original optimized cost, not the baseline schedule.")
                    st.session_state["last_whatif"] = {"matrix": m2, "periods": edited_p.copy(), "cost": new_cost}

with tab_model:
    st.subheader("Linear programming formulation")
    st.markdown(r"""
**Decision variable**

Let \(x_{ij}\) be the electricity (kWh/day) allocated to appliance \(i\) in tariff period \(j\).

**Objective: minimize total electricity cost**

\[
\min Z = \sum_{i=1}^{n}\sum_{j=1}^{m} c_j x_{ij}
\]

where \(c_j\) is the tariff rate (Rs/kWh) for period \(j\).

**Appliance energy requirements**

\[
\sum_{j=1}^{m}x_{ij}=d_i, \quad i=1,\ldots,n
\]

Each appliance receives its required daily energy \(d_i\).

**Tariff-period capacity constraints**

\[
\sum_{i=1}^{n}x_{ij}\leq C_j, \quad j=1,\ldots,m
\]

The total energy assigned to a period cannot exceed its available capacity \(C_j\).

**Non-negativity**

\[
x_{ij}\geq 0
\]

The model is a linear program (LP). The app solves it using SciPy's HiGHS linear optimization interface. The optimizer returns an optimal feasible allocation when one exists.
""")
    st.info("Interpretation: when tariffs differ and capacity is limited, the optimizer prioritizes lower-cost periods while ensuring that every appliance's energy requirement is met.")
    st.markdown("**Important modeling limitation**")
    st.write("This is a continuous energy-allocation model. It can split an appliance's energy across periods and does not model exact start times, operating duration, minimum run times, comfort constraints, or on/off decisions. Those features require a time-indexed or mixed-integer optimization model.")

with tab_guide:
    st.subheader("Suggested live classroom demonstration")
    st.markdown("""
1. Select **Live demonstration data** in the sidebar.
2. In Household Setup, explain the three appliances and three tariff periods.
3. Point out the total daily demand and total available capacity.
4. Click **Optimize electricity consumption**.
5. Open Optimization Results. Explain the allocation matrix: each row meets one appliance's demand, while each column respects a period capacity.
6. Compare baseline cost with optimized cost. The baseline fills expensive periods first; the optimized schedule minimizes cost.
7. Open What-if Experiments. Increase the off-peak tariff or reduce a period capacity, then rerun the scenario.
8. Explain the mathematical model and identify the decision variables, objective function, constraints, and non-negativity conditions.
9. Switch to **Custom household inputs** and enter a household's own appliance energy estimates and tariff/capacity values.
""")
    st.markdown("**Sample data (illustrative only)**")
    st.dataframe(pd.concat([
        SAMPLE_APPLIANCES.assign(Type="Appliance")[["Type", "Appliance", "Daily energy (kWh)"]].rename(columns={"Appliance":"Name", "Daily energy (kWh)":"Energy / tariff"}),
        SAMPLE_PERIODS.assign(Type="Tariff period")[["Type", "Period", "Tariff (Rs/kWh)"]].rename(columns={"Period":"Name", "Tariff (Rs/kWh)":"Energy / tariff"})
    ], ignore_index=True).fillna(""), hide_index=True, use_container_width=True)
    st.warning("The sample tariffs are hypothetical values for demonstrating optimization. They are not represented as current official electricity tariffs. Enter the rates applicable to your own tariff category for a realistic estimate.")
    st.caption("This tool is a decision-support demonstration. It does not connect to a smart meter, utility account, or appliance controller.")

st.divider()
st.caption(f"Smart Electricity Consumption Optimization System • LP optimization • Session date: {datetime.now().strftime('%d %b %Y')}")
