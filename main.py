# main.py
"""
Demo script: runs an end-to-end flow for a ticker.
Usage:
  python main.py --ticker AAPL --demo
"""

import argparse
import json
from advisor_agent import AdvisorAgent

# Example knowledge base (list of rule dicts compatible with resolution.py)
DEFAULT_KB = [
    {'type': 'never_sector', 'description': 'Never invest in Oil', 'sector': 'Oil'},
    {'type': 'only_if_low_volatility', 'description': 'Only invest if volatility < 0.30', 'threshold': 0.30},
    {'type': 'require_sector', 'description': 'Prefer Tech only rule example', 'sector': 'Tech'},
    # {'type': 'minimum_price', 'description': 'Minimum price > X', 'min_price': 10}
]

def run_demo(ticker='AAPL'):
    agent = AdvisorAgent()
    print("Fetching and preprocessing universe (this may take a little while)...")
    raw, processed = agent.perception_and_preprocess()
    print("Universe processed. Running ML+Logic for ticker:", ticker)

    out = agent.ml_analysis_and_decision(processed, DEFAULT_KB, ticker)
    print("\n=== RECOMMENDATION ===")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        run_demo(args.ticker)
    else:
        print("Run with --demo to run demo, e.g. python main.py --demo --ticker AAPL")
