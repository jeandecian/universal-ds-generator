from datetime import datetime
import logging
from typing import Final, List, Tuple
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DEFAULT_DATASET_SIZE: Final[int] = 100_000
DEFAULT_SEED: Final[int] = 42
OUTPUT_FILENAME: Final[str] = 'dataset.csv'

PHRASES_POSITIVE: Final[List[str]] = ["excellent service", "highly recommend", "clean energy", "smooth transaction", "perfect"]
PHRASES_NEGATIVE: Final[List[str]] = ["terrible latency", "way too expensive", "high carbon footprint", "server crashed", "bad"]
PHRASES_NEUTRAL: Final[List[str]] = ["it was okay", "average performance", "normal day", "as expected"]

ENERGY_COEFFS: Final[dict] = {"intercept": 10.0, "sq_ft_weight": 0.05, "temp_weight": -0.3}
CARBON_COEFFS: Final[dict] = {"base_scale": 2.5, "exp_growth": 0.02, "traffic_weight": 15.0}
SERVER_LOG_ODDS: Final[dict] = {"intercept": -5.5, "cpu_weight": 0.05, "network_weight": 0.0008}


def _generate_environment_and_demographics(num_rows: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    start_date: np.datetime64 = np.datetime64('2026-01-01T00:00:00')
    timestamps: np.ndarray = start_date + np.arange(num_rows) * np.timedelta64(5, 'm')
    
    hours: np.ndarray = (timestamps.astype('datetime64[h]') - timestamps.astype('datetime64[D]')).astype(np.int32)
    temperature: np.ndarray = (15 + 10 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 2, size=num_rows)).round(1)
    
    age: np.ndarray = rng.integers(18, 75, size=num_rows).astype(np.int8)
    income: np.ndarray = rng.normal(55000, 15000, size=num_rows).round(2)
    
    return timestamps, temperature, age, income


def _generate_infrastructure_metrics(num_rows: int, temperature: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    square_footage: np.ndarray = rng.uniform(500, 5000, size=num_rows).round(1)
    
    energy_noise: np.ndarray = rng.normal(0, 5, size=num_rows)
    energy_consumption: np.ndarray = (
        ENERGY_COEFFS["intercept"] 
        + (ENERGY_COEFFS["sq_ft_weight"] * square_footage) 
        + (ENERGY_COEFFS["temp_weight"] * temperature) 
        + energy_noise
    ).round(2)
    
    traffic_density: np.ndarray = rng.uniform(0.1, 1.0, size=num_rows).round(2)
    carbon_noise: np.ndarray = rng.normal(0, 2, size=num_rows)
    carbon_emissions: np.ndarray = (
        CARBON_COEFFS["base_scale"] * np.exp(CARBON_COEFFS["exp_growth"] * energy_consumption) 
        + (CARBON_COEFFS["traffic_weight"] * traffic_density) 
        + carbon_noise
    ).round(2)
    
    return square_footage, energy_consumption, carbon_emissions


def _generate_telemetry_and_failures(num_rows: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cpu_usage: np.ndarray = rng.uniform(10, 95, size=num_rows)
    network_traffic: np.ndarray = rng.normal(500, 150, size=num_rows)
    
    anomaly_count: int = max(1, int(num_rows * 0.01))
    anomaly_indices: np.ndarray = rng.choice(num_rows, size=anomaly_count, replace=False)
    network_traffic[anomaly_indices] *= 3.0  
    
    log_odds: np.ndarray = (
        SERVER_LOG_ODDS["intercept"] 
        + (SERVER_LOG_ODDS["cpu_weight"] * cpu_usage) 
        + (SERVER_LOG_ODDS["network_weight"] * network_traffic)
    )
    prob_crash: np.ndarray = 1 / (1 + np.exp(-log_odds))
    is_server_down: np.ndarray = rng.binomial(1, prob_crash).astype(np.int8)
    
    return cpu_usage, network_traffic, is_server_down


def _generate_nlp_and_segments(num_rows: int, income: np.ndarray, energy_consumption: np.ndarray, 
                               is_server_down: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    purchase_amount: np.ndarray = np.clip((income * 0.05 + rng.normal(0, 500, size=num_rows)), 5, None).round(2)
    
    segment_conditions: List[np.ndarray] = [
        (income > 75000) & (energy_consumption < 50),
        (income > 70000),
        (income < 35000)
    ]
    segment_choices: List[str] = ["Premium_Eco", "Premium", "Budget"]
    customer_segment: np.ndarray = np.select(segment_conditions, segment_choices, default="Standard")
            
    pos_samples: np.ndarray = rng.choice(PHRASES_POSITIVE, size=num_rows)
    neg_samples_1: np.ndarray = rng.choice(PHRASES_NEGATIVE, size=num_rows)
    neg_samples_2: np.ndarray = rng.choice(PHRASES_NEGATIVE, size=num_rows)
    neu_samples: np.ndarray = rng.choice(PHRASES_NEUTRAL, size=num_rows)

    feedback: np.ndarray = np.select(
        condlist=[is_server_down == 1, customer_segment == "Premium_Eco", customer_segment == "Budget"],
        choicelist=[
            np.char.add(np.char.add(neg_samples_1, "! "), neg_samples_2),
            np.char.add(np.char.add(pos_samples, " and "), neu_samples),
            np.char.add(np.char.add(neu_samples, " but "), neg_samples_1)
        ],
        default=neu_samples
    )

    ratings: np.ndarray = np.select(
        condlist=[is_server_down == 1, customer_segment == "Premium_Eco", customer_segment == "Budget"],
        choicelist=[
            rng.choice([1, 2], size=num_rows),
            rng.choice([4, 5], size=num_rows),
            rng.choice([2, 3], size=num_rows)
        ],
        default=rng.choice([3, 4], size=num_rows)
    ).astype(np.int8)

    return purchase_amount, customer_segment, feedback, ratings


def generate_universal_dataset(num_rows: int = DEFAULT_DATASET_SIZE, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    if num_rows <= 0:
        raise ValueError(f"Argument 'num_rows' must be a positive integer non-zero value. Received: {num_rows}")

    rng: np.random.Generator = np.random.default_rng(seed=seed)

    timestamps: np.ndarray
    temperature: np.ndarray
    age: np.ndarray
    income: np.ndarray
    timestamps, temperature, age, income = _generate_environment_and_demographics(num_rows, rng)
    
    square_footage: np.ndarray
    energy_consumption: np.ndarray
    carbon_emissions: np.ndarray
    square_footage, energy_consumption, carbon_emissions = _generate_infrastructure_metrics(num_rows, temperature, rng)
    
    cpu_usage: np.ndarray
    network_traffic: np.ndarray
    is_server_down: np.ndarray
    cpu_usage, network_traffic, is_server_down = _generate_telemetry_and_failures(num_rows, rng)
    
    purchase_amount: np.ndarray
    customer_segment: np.ndarray
    feedback: np.ndarray
    ratings: np.ndarray
    purchase_amount, customer_segment, feedback, ratings = _generate_nlp_and_segments(
        num_rows, income, energy_consumption, is_server_down, rng
    )

    return pd.DataFrame({
        'Timestamp': timestamps,
        'Age': age,  
        'Income': income,
        'Square_Footage': square_footage,
        'Temperature_C': temperature,
        'Traffic_Density': rng.uniform(0.1, 1.0, size=num_rows).round(2),
        'CPU_Usage_Pct': cpu_usage.round(1),
        'Network_Traffic_MB': network_traffic.round(1),
        'Purchase_Amount_USD': purchase_amount,
        'Customer_Feedback': feedback,
        'Review_Rating': ratings,                    
        'Energy_Consumption': energy_consumption,        
        'Carbon_Emissions': carbon_emissions,            
        'Is_Server_Down': is_server_down,                
        'Customer_Segment': customer_segment             
    })


if __name__ == '__main__':
    target_rows: int = 100_000
    chunk_size: int = 50_000
    
    logging.info(f"Target system allocation configured for {target_rows:,} lines.")
    
    open(OUTPUT_FILENAME, 'w').close()

    start_row: int
    for idx, start_row in enumerate(range(0, target_rows, chunk_size)):
        current_chunk_size: int = min(chunk_size, target_rows - start_row)
        logging.info(f"Processing matrix allocation chunk #{idx + 1} ({current_chunk_size:,} records)...")
        
        df_chunk: pd.DataFrame = generate_universal_dataset(num_rows=current_chunk_size, seed=DEFAULT_SEED + idx)
        df_chunk.to_csv(OUTPUT_FILENAME, index=False, header=(idx == 0), mode='a')

    logging.info(f"Operational deployment successful. Consolidated dataset routed to: '{OUTPUT_FILENAME}'")