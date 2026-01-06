# applications/banking.py
def portfolio_value(portfolio: dict, market_prices: dict) -> float:
    total = 0.0
    for t, qty in portfolio.items():
        total += market_prices.get(t, 0.0) * qty
    return total

def portfolio_pnl(portfolio: dict, market_prices: dict, avg_buy_prices: dict) -> dict:
    out = {}
    total = 0.0
    for t, qty in portfolio.items():
        current = market_prices.get(t, 0.0)
        buy = avg_buy_prices.get(t, 0.0)
        pl = (current - buy) * qty
        out[t] = pl
        total += pl
    out['total'] = total
    return out
