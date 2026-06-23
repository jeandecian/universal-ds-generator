# Universal Synthetic Dataset Generator

A high-performance, fully vectorized Python utility designed to generate highly coherent, multi-domain synthetic datasets. This engine bypasses slow row-by-row Python iterations in favor of NumPy vectorization and Pandas chunk-based streaming, enabling efficient generation of millions of records without volatile memory exhaustion.

## System Architecture & Variable Relationships

The dataset is built as a directed dependency graph. Rather than generating separate, uncorrelated distributions, independent base variables (demographics, time, space) cascade through downstream mathematical engines to generate structurally dependent system telemetry, economic factors, environmental footprints, and textual feedback.

```mermaid
flowchart TD
    %% Base Independent Features
    subgraph Base_Layer [1. Independent Base Layer]
        TS[Timestamp]
        AGE[Age]
        INC[Income]
        SQFT[Square Footage]
        TD[Traffic Density]
        CPU[CPU Usage Pct]
        NET_BASE[Network Traffic MB]
    end

    %% Environmental Engine
    subgraph Env_Engine [2. Temporal & Thermal Engine]
        HOURS[Hour Extraction]
        TEMP[Temperature C]
        TS --> HOURS
        HOURS -->|Sinusoidal Wave Form| TEMP
    end

    %% Physical and Infrastructure Target Engine
    subgraph Infra_Engine [3. Infrastructure & Target Engine]
        ENG[Energy Consumption]
        CARB[Carbon Emissions]
        
        SQFT -->|Linear +| ENG
        TEMP -->|Linear -| ENG
        
        ENG -->|Exponential Growth| CARB
        TD -->|Linear Acceleration+| CARB
    end

    %% Operations and Telemetry Engine
    subgraph Operational_Engine [4. IT Telemetry & Failure Engine]
        ANOM{"1% Anomaly Filter"}
        NET_SPIKE[Network Traffic with Spikes]
        CRASH[Is Server Down]
        
        NET_BASE --> ANOM
        ANOM -->|True: 3x Multiplier| NET_SPIKE
        ANOM -->|False: Base Value| NET_SPIKE
        
        CPU -->|Logistic Weights| CRASH
        NET_SPIKE -->|Logistic Weights| CRASH
    end

    %% Economic and Behavioral Mapping
    subgraph Behavioral_Engine [5. Economic & Consumer Behavior Engine]
        PURCH[Purchase Amount USD]
        SEG[Customer Segment]
        FEED[Customer Feedback]
        RATE[Review Rating]
        
        INC -->|Linear Progression| PURCH
        INC -->|Conditional Thresholds| SEG
        ENG -->|Conditional Thresholds| SEG
        
        CRASH -->|Override Hierarchy| FEED
        SEG -->|Conditional Matrix Mappings| FEED
        
        CRASH -->|Low Boundary Constraint| RATE
        SEG -->|Stratified Ranges| RATE
    end

    %% Styling and Themes
    classDef base fill:#f9f9f9,stroke:#333,stroke-width:1px;
    classDef env fill:#e1f5fe,stroke:#0288d1,stroke-width:1px;
    classDef infra fill:#efebe9,stroke:#5d4037,stroke-width:1px;
    classDef tele fill:#ffebee,stroke:#c62828,stroke-width:1px;
    classDef behavior fill:#efe8ff,stroke:#673ab7,stroke-width:1px;
    
    class TS,AGE,INC,SQFT,TD,CPU,NET_BASE base;
    class HOURS,TEMP env;
    class ENG,CARB infra;
    class ANOM,NET_SPIKE,CRASH tele;
    class PURCH,SEG,FEED,RATE behavior;
```

## Features

- **Mathematical Data Coherence:** Features span across physical, economic, and operational boundaries, introducing non-linear dependencies, exponential relationships, and realistic systemic noise.
- **DDoS/Operational Anomaly Injection:** Integrates a realistic telemetry simulation with discrete unsupervised anomaly layers and probabilistic logistic server failure metrics.
- **Vectorized NLP Mapping:** Bakes immediate textual review feedback and matching ordinal scores using native NumPy character block allocations rather than slow string parsing loops.
- **Production-Ready Resource Management:** Implements input parameter constraint bounds, runtime step telemetry via standard logging protocols, and low-footprint type allocations (`np.int8`) streamed progressively to disk in chunks of 50,000.

## Dataset Features & Target Schema

The generated data output maps an interconnected enterprise or system network context across 15 structured parameters:

| Column Name           | Data Type        | Analytical Domain            | Definition / Underlying Relationship                                                                  |
| :-------------------- | :--------------- | :--------------------------- | :---------------------------------------------------------------------------------------------------- |
| `Timestamp`           | `datetime64[ns]` | Time-Series                  | Sequential entries scaling in deterministic 5-minute increments.                                      |
| `Age`                 | `int8`           | Demographics                 | Uniformly distributed demographic profile bound between 18 and 75.                                    |
| `Income`              | `float64`        | Demographics / Economics     | Standard Gaussian distribution centered around \$55,000 ($\sigma = 15,000$).                          |
| `Square_Footage`      | `float64`        | Real Estate / Infrastructure | Real estate capacity bounds ranging uniformly from 500 to 5,000 sq ft.                                |
| `Temperature_C`       | `float64`        | Environment                  | Sinusoidal daily thermal cycles mimicking predictable day/night ambient fluctuations.                 |
| `Traffic_Density`     | `float64`        | Infrastructure Logistics     | Network/Grid volume utilization constraints ranging from 0.1 to 1.0.                                  |
| `CPU_Usage_Pct`       | `float64`        | Server Telemetry             | Uniformly simulated infrastructure utilization boundary metrics (10% to 95%).                         |
| `Network_Traffic_MB`  | `float64`        | Server Telemetry             | Normally distributed traffic centered at 500MB with a 1% anomaly space (multiplied $3\times$).        |
| `Purchase_Amount_USD` | `float64`        | Transactional Economics      | Financial metric tied linearly to income with added normal variance, clipped at \$5 minimum.          |
| `Customer_Feedback`   | `object (str)`   | Natural Language Processing  | Text feedback generated via conditional vector filters corresponding to systemic states.              |
| `Review_Rating`       | `int8`           | Ordinal Classification       | Stratified feedback scores (1 to 5) mapped dynamically to operational and segment status.             |
| `Energy_Consumption`  | `float64`        | Linear Regression Target     | Power usage governed linearly by `Square_Footage` (+), `Temperature_C` (-), and random noise.         |
| `Carbon_Emissions`    | `float64`        | Non-Linear Regression Target | Environmental index scaling exponentially with energy load, accelerated by grid traffic density.      |
| `Is_Server_Down`      | `int8`           | Binary Classification Target | System failure state ($0$ or $1$) derived probabilistically via logistic sigmoid on telemetry stress. |
| `Customer_Segment`    | `object (str)`   | Multi-Class Target           | Categorical cluster tags (`Premium_Eco`, `Premium`, `Budget`, `Standard`) bound by rules.             |

## Inter-Variable Relationships & Mathematical Signals

The engine ensures that modern machine learning models have access to precise, underlying signal pathways to uncover:

1. **Linear Targets:** `Energy_Consumption` is a direct function of physical variables:
   $$\text{Energy} = 10.0 + (0.05 \times \text{Square\_Footage}) - (0.3 \times \text{Temperature\_C}) + \mathcal{N}(0, 5)$$
2. **Non-Linear Systems:** `Carbon_Emissions` uses an exponential growth curves representing efficiency losses:
   $$\text{Carbon} = 2.5 \times e^{0.02 \times \text{Energy\_Consumption}} + (15.0 \times \text{Traffic\_Density}) + \mathcal{N}(0, 2)$$
3. **Probabilistic Systemic Collapses:** `Is_Server_Down` is derived through a logistic sigmoid function linking network traffic volume and CPU saturation:
   $$P(\text{Crash}) = \frac{1}{1 + e^{-\text{LogOdds}}}$$
   $$\text{LogOdds} = -5.5 + (0.05 \times \text{CPU\_Usage\_Pct}) + (0.0008 \times \text{Network\_Traffic\_MB})$$

## Getting Started

### Prerequisites

Ensure you have a modern Python environment installed with the necessary mathematical dependencies:

```bash
pip install numpy pandas
```
