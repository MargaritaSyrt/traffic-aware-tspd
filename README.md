This project implements two approaches for the Truck-and-Drone Problem (TSP-D):
- Genetic Algorithm (GA) with type-aware chromosomes and local search.
- Deep Reinforcement Learning (DRL) using an attention-based neural network.


# Input
Real coordinates are stored in real_coordinates.txt (Python list format), the first coordinate is a depot.

# Run
1. GA
cd GA
venv/bin/python3 tspd_google.py
- Loads coordinates from real_coordinates.txt.
- Runs LKH for initial TSP tour, converts to TSPD, executes GA.
- Saves results to GA/results/ (.html route, .tsp, .par, .tour, logs).

2. DRL 
cd DRL
venv/bin/python3 main.py [options]
(Check main.py --help for available parameters.)


# Requirements
- Python 3.10+
- Install dependencies:
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt 
- For GA: LKH solver installed and accessible. 
- Optional: .env file with api_key for Google Maps Distance Matrix.


# calc_statistic.py compares GA and DRL performance:
- Mean, std deviation, 95% CI 
- Boxplots, CDF plots 
- t-test & Mann–Whitney U test
# Run: venv/bin/python3 calc_statistic.py
