# tests/test_full_flow.py
"""
Quick test script: runs the demo flow for 1 ticker and prints results.
"""

from main import run_demo

def test_run():
    print("Running full flow demo for AAPL...")
    run_demo('AAPL')

if __name__ == "__main__":
    test_run()
