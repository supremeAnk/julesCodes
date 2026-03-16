import pandas as pd
import numpy as np
import json
from scipy.stats import norm
from datetime import datetime, timedelta

# Load Configuration
with open('config.json', 'r') as f:
    config = json.load(f)

STRAT = config['strategy']
COSTS = config['costs']
LOT_SIZE = STRAT.get('lot_size', 1) # Default to 1 if not specified

# Black-Scholes Functions
def black_scholes_delta(S, K, T, r, sigma, option_type='c'):
    if T <= 0: return 0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    if option_type == 'c':
        return norm.cdf(d1)
    else:
        return norm.cdf(d1) - 1

def black_scholes_price(S, K, T, r, sigma, option_type='c'):
    if T <= 0:
        if option_type == 'c': return max(0, S - K)
        else: return max(0, K - S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'c':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def find_strike_by_delta(S, T, r, sigma, target_delta, option_type='c'):
    step = STRAT['strike_step']
    strikes = np.arange(int(S*0.7), int(S*1.3), step)
    best_strike = S
    min_diff = float('inf')
    for K in strikes:
        delta = black_scholes_delta(S, K, T, r, sigma, option_type)
        if abs(abs(delta) - abs(target_delta)) < min_diff:
            min_diff = abs(abs(delta) - abs(target_delta))
            best_strike = K
    return best_strike

def calculate_costs(premium_total_per_unit, num_legs=4):
    # Brokerage is per order (not per unit)
    brokerage = COSTS['brokerage_per_order'] * num_legs

    # Taxes are on total premium value (premium * lot_size)
    total_premium_value = premium_total_per_unit * LOT_SIZE
    stt = total_premium_value * (COSTS['stt_percent'] / 100)
    txn = total_premium_value * (COSTS['txn_charges_percent'] / 100)
    gst = (brokerage + txn) * (COSTS['gst_percent'] / 100)

    return brokerage + stt + txn + gst

def get_expiry_date(date, all_dates):
    month_dates = [d for d in all_dates if d.year == date.year and d.month == date.month]
    return max(month_dates)

def backtest(limit_month=None):
    bn_df = pd.read_csv("banknifty_2023.csv", header=[0, 1], index_col=0, parse_dates=True)
    vix_df = pd.read_csv("vix_2023.csv", header=[0, 1], index_col=0, parse_dates=True)

    bn_df.columns = bn_df.columns.get_level_values(0)
    vix_df.columns = vix_df.columns.get_level_values(0)

    data = bn_df.join(vix_df[['Close']], rsuffix='_VIX')
    data.rename(columns={'Close_VIX': 'VIX'}, inplace=True)
    data['VIX'] = data['VIX'] / 100.0

    r = STRAT['risk_free_rate']
    all_dates = data.index.tolist()

    trades = []

    data['month_period'] = data.index.to_period('M')
    for month, month_data in data.groupby('month_period'):
        if limit_month and str(month) != limit_month:
            continue

        print(f"\n--- Processing {month} ---")

        first_day_close = month_data.iloc[0]['Close']
        atm_strike = round(first_day_close / 100) * 100
        expiry_date = get_expiry_date(month_data.index[0], all_dates)

        comb_rows = []
        for curr_date, row in month_data.iterrows():
            T = (expiry_date - curr_date).days / 365.0
            spot_close = row['Close']
            vix = row['VIX']
            close_price = black_scholes_price(spot_close, atm_strike, T, r, vix, 'c') + \
                          black_scholes_price(spot_close, atm_strike, T, r, vix, 'p')

            spot_high, spot_low = row['High'], row['Low']
            h1 = black_scholes_price(spot_high, atm_strike, T, r, vix, 'c') + black_scholes_price(spot_high, atm_strike, T, r, vix, 'p')
            h2 = black_scholes_price(spot_low, atm_strike, T, r, vix, 'c') + black_scholes_price(spot_low, atm_strike, T, r, vix, 'p')

            comb_rows.append({'Date': curr_date, 'Close': close_price, 'High': max(h1, h2, close_price), 'Low': min(h1, h2, close_price)})

        comb_df = pd.DataFrame(comb_rows).set_index('Date')

        position = None
        for i in range(1, len(month_data)):
            curr_date = month_data.index[i]
            prev_date = month_data.index[i-1]
            curr_comb = comb_df.loc[curr_date]
            prev_comb = comb_df.loc[prev_date]

            if position is None:
                if curr_comb['Close'] < prev_comb['Low']:
                    S, V = month_data.iloc[i]['Close'], month_data.iloc[i]['VIX']
                    T = (expiry_date - curr_date).days / 365.0
                    if T <= 0: continue

                    sc = find_strike_by_delta(S, T, r, V, STRAT['short_delta'], 'c')
                    sp = find_strike_by_delta(S, T, r, V, -STRAT['short_delta'], 'p')
                    bc = find_strike_by_delta(S, T, r, V, STRAT['long_delta'], 'c')
                    bp = find_strike_by_delta(S, T, r, V, -STRAT['long_delta'], 'p')

                    legs = [(sc, 'c', -1), (sp, 'p', -1), (bc, 'c', 1), (bp, 'p', 1)]

                    entry_premiums = [black_scholes_price(S, k, T, r, V, t) for k, t, q in legs]
                    adj_premiums = [p - COSTS['slippage_points_per_leg'] if q < 0 else p + COSTS['slippage_points_per_leg']
                                   for p, (k, t, q) in zip(entry_premiums, legs)]

                    entry_credit_per_unit = sum([-p*q for p, (k, t, q) in zip(adj_premiums, legs)])
                    total_premium_per_unit = sum(adj_premiums)
                    entry_costs = calculate_costs(total_premium_per_unit)

                    position = {
                        'entry_date': curr_date, 'legs': legs,
                        'entry_credit': entry_credit_per_unit * LOT_SIZE, 'entry_costs': entry_costs
                    }
                    print(f"  [ENTRY] {curr_date.date()} | Net Credit: {position['entry_credit']:.2f} | Costs: {entry_costs:.2f}")
            else:
                if curr_comb['Close'] > prev_comb['High'] or curr_date == expiry_date:
                    S, V = month_data.iloc[i]['Close'], month_data.iloc[i]['VIX']
                    T = (expiry_date - curr_date).days / 365.0

                    exit_premiums = [black_scholes_price(S, k, T, r, V, t) for k, t, q in position['legs']]
                    adj_premiums = [p + COSTS['slippage_points_per_leg'] if q < 0 else p - COSTS['slippage_points_per_leg']
                                   for p, (k, t, q) in zip(exit_premiums, position['legs'])]

                    exit_cost_per_unit = sum([p*(-q) for p, (k, t, q) in zip(adj_premiums, position['legs'])])
                    total_premium_per_unit = sum(adj_premiums)
                    exit_costs = calculate_costs(total_premium_per_unit)

                    gross_pnl = position['entry_credit'] - (exit_cost_per_unit * LOT_SIZE)
                    net_pnl = gross_pnl - position['entry_costs'] - exit_costs

                    trades.append({'entry': position['entry_date'], 'exit': curr_date, 'gross_pnl': gross_pnl, 'net_pnl': net_pnl, 'costs': position['entry_costs'] + exit_costs})
                    print(f"  [EXIT] {curr_date.date()} | Gross PnL: {gross_pnl:.2f} | Net PnL: {net_pnl:.2f}")
                    position = None

    if not trades: return
    df = pd.DataFrame(trades)
    print(f"\nSummary for {limit_month or 'Full Year'}:")
    print(f"Lot Size: {LOT_SIZE}")
    print(f"Total Trades: {len(df)}")
    print(f"Gross PnL: {df['gross_pnl'].sum():.2f}")
    print(f"Total Costs: {df['costs'].sum():.2f}")
    print(f"Net PnL: {df['net_pnl'].sum():.2f}")
    print(f"Win Rate (Net): {(df['net_pnl']>0).mean()*100:.1f}%")

if __name__ == "__main__":
    import sys
    month = sys.argv[1] if len(sys.argv) > 1 else None
    backtest(month)
