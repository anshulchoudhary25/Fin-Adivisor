# applications/insurance.py
def compute_risk_score(volatility: float, predicted_return: float, diversification: float = 0.0) -> float:
    # 0 (safe) - 100 (risky)
    score = (volatility * 100) - (predicted_return * 50) + (diversification * 10)
    return max(0.0, min(100.0, score))

def suggest_stop_loss(current_price: float, risk_score: float) -> float:
    if risk_score < 20:
        return current_price * 0.82
    elif risk_score < 50:
        return current_price * 0.9
    else:
        return current_price * 0.95
