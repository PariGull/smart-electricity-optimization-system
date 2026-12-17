# Smart Electricity Consumption Optimization System

A Python + Streamlit application that uses linear programming to allocate household appliance energy demand across tariff periods at minimum cost.

## Features
- Live demonstration dataset and custom household inputs
- Editable appliance energy demand, tariff rates, and period capacity limits
- Linear programming optimization using SciPy / HiGHS
- Baseline-versus-optimized cost comparison
- Allocation tables, capacity checks, and interactive Plotly charts
- What-if analysis for changing tariffs and capacities
- CSV downloads for allocation and cost summary
- Mathematical model and classroom demonstration workflow

## Requirements
- Python 3.10 or newer (Python 3.12 is supported)
- Internet connection only for installing Python packages

## Windows setup (PowerShell)
1. Extract or clone this repository.
2. Open the project folder in VS Code.
3. Open Terminal > New Terminal (PowerShell).
4. Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

5. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

6. Run the app:

```powershell
streamlit run app.py
```

Open the local URL, normally http://localhost:8501.

## How to use
1. Choose Live demonstration data or Custom household inputs in the sidebar.
2. In Household Setup, edit appliance names and daily energy requirements (kWh).
3. Edit tariff periods, tariff rates (Rs/kWh), and maximum energy capacities (kWh).
4. Ensure total available capacity is at least total appliance demand.
5. Click **Optimize electricity consumption**.
6. Review the optimal allocation, cost savings, charts, and validation checks.
7. Use What-if Experiments to change rates/capacities and test scenarios.
8. Download the allocation and summary CSV files if required.

## Mathematical model
Decision variable x[i,j] is the kWh/day assigned to appliance i in tariff period j.

Minimize:

Z = sum_i sum_j tariff[j] * x[i,j]

Subject to:
- For every appliance i: sum_j x[i,j] = daily_demand[i]
- For every tariff period j: sum_i x[i,j] <= capacity[j]
- x[i,j] >= 0

The implementation uses scipy.optimize.linprog(method="highs").

## Sample demonstration
- Water pump: 1.5 kWh/day
- Electric geyser: 2.0 kWh/day
- Air conditioner: 3.0 kWh/day
- Off-peak: Rs. 20/kWh, capacity 3 kWh
- Shoulder: Rs. 35/kWh, capacity 2 kWh
- Peak: Rs. 50/kWh, capacity 2 kWh

Total demand is 6.5 kWh/day and total capacity is 7 kWh/day. Sample tariffs are hypothetical and are not official current electricity rates.

## Assumptions and limitations
- The LP is a continuous energy-allocation model. It allows an appliance's energy to be divided among periods.
- It does not model exact start times, run durations, minimum on/off times, comfort, or binary switching.
- It does not control appliances or connect to smart meters.
- Use measured household kWh and the tariff applicable to the consumer category for realistic estimates.

## Project structure

```text
smart-electricity-optimization-system/
├── app.py
├── requirements.txt
├── README.md
└── sample_data/
    ├── sample_appliances.csv
    └── sample_tariffs.csv
```
