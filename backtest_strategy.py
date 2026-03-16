import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import datetime, timedelta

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
    strikes = np.arange(int(S*0.7), int(S*1.3), 100)
    best_strike = S
    min_diff = float('inf')
    for K in strikes:
        delta = black_scholes_delta(S, K, T, r, sigma, option_type)
        if abs(abs(delta) - abs(target_delta)) < min_diff:
            min_diff = abs(abs(delta) - abs(target_delta))
            best_strike = K
    return best_strike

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

    r = 0.07
    all_dates = data.index.tolist()

    results = []
    trades = []

    data['month_period'] = data.index.to_period('M')
    for month, month_data in data.groupby('month_period'):
        if limit_month and str(month) != limit_month:
            continue

        print(f"\n--- Processing {month} ---")

        first_day_close = month_data.iloc[0]['Close']
        atm_strike = round(first_day_close / 100) * 100
        expiry_date = get_expiry_date(month_data.index[0], all_dates)

        print(f"1st Day Close: {first_day_close:.2f}, ATM Strike: {atm_strike}, Expiry: {expiry_date.date()}")

        # Combined Chart Calculation
        comb_rows = []
        for curr_date, row in month_data.iterrows():
            T = (expiry_date - curr_date).days / 365.0
            spot_close = row['Close']
            spot_high = row['High']
            spot_low = row['Low']
            vix = row['VIX']

            close_price = black_scholes_price(spot_close, atm_strike, T, r, vix, 'c') + \
                          black_scholes_price(spot_close, atm_strike, T, r, vix, 'p')

            # Estimate High/Low of combination
            h1 = black_scholes_price(spot_high, atm_strike, T, r, vix, 'c') + black_scholes_price(spot_high, atm_strike, T, r, vix, 'p')
            h2 = black_scholes_price(spot_low, atm_strike, T, r, vix, 'c') + black_scholes_price(spot_low, atm_strike, T, r, vix, 'p')

            comb_rows.append({
                'Date': curr_date,
                'Close': close_price,
                'High': max(h1, h2, close_price),
                'Low': min(h1, h2, close_price)
            })

        comb_df = pd.DataFrame(comb_rows).set_index('Date')

        # Trading Logic
        position = None
        for i in range(1, len(month_data)):
            curr_date = month_data.index[i]
            prev_date = month_data.index[i-1]

            curr_comb = comb_df.loc[curr_date]
            prev_comb = comb_df.loc[prev_date]

            if position is None:
                # ENTRY Logic: Close < prev Low
                if curr_comb['Close'] < prev_comb['Low']:
                    S = month_data.iloc[i]['Close']
                    V = month_data.iloc[i]['VIX']
                    T = (expiry_date - curr_date).days / 365.0

                    if T <= 0: continue

                    sc = find_strike_by_delta(S, T, r, V, 0.4, 'c')
                    sp = find_strike_by_delta(S, T, r, V, -0.4, 'p')
                    bc = find_strike_by_delta(S, T, r, V, 0.2, 'c')
                    bp = find_strike_by_delta(S, T, r, V, -0.2, 'p')

                    entry_credit = (black_scholes_price(S, sc, T, r, V, 'c') +
                                    black_scholes_price(S, sp, T, r, V, 'p') -
                                    black_scholes_price(S, bc, T, r, V, 'c') -
                                    black_scholes_price(S, bp, T, r, V, 'p'))

                    position = {'entry_date': curr_date, 'strikes': (bp, sp, sc, bc), 'entry_credit': entry_credit}
                    print(f"  [SIGNAL] Combined Close ({curr_comb['Close']:.2f}) < Prev Low ({prev_comb['Low']:.2f})")
                    print(f"  [ENTRY] {curr_date.date()} | Credit: {entry_credit:.2f} | Strikes: {position['strikes']}")
            else:
                # EXIT Logic: Close > prev High
                if curr_comb['Close'] > prev_comb['High'] or curr_date == expiry_date:
                    S = month_data.iloc[i]['Close']
                    V = month_data.iloc[i]['VIX']
                    T = (expiry_date - curr_date).days / 365.0

                    exit_cost = (black_scholes_price(S, position['strikes'][2], T, r, V, 'c') +
                                 black_scholes_price(S, position['strikes'][1], T, r, V, 'p') -
                                 black_scholes_price(S, position['strikes'][3], T, r, V, 'c') -
                                 black_scholes_price(S, position['strikes'][0], T, r, V, 'p'))

                    pnl = position['entry_credit'] - exit_cost
                    trades.append({'entry': position['entry_date'], 'exit': curr_date, 'pnl': pnl})

                    reason = "Expiry" if curr_date == expiry_date else f"Combined Close ({curr_comb['Close']:.2f}) > Prev High ({prev_comb['High']:.2f})"
                    print(f"  [SIGNAL] {reason}")
                    print(f"  [EXIT] {curr_date.date()} | PnL: {pnl:.2f}")
                    position = None

    if not trades: return
    df_trades = pd.DataFrame(trades)
    print(f"\nSummary for {limit_month or 'Full Year'}:")
    print(f"Trades: {len(df_trades)}, Total PnL: {df_trades['pnl'].sum():.2f}, Win Rate: {(df_trades['pnl']>0).mean()*100:.1f}%")

if __name__ == "__main__":
    import sys
    month = sys.argv[1] if len(sys.argv) > 1 else None
    backtest(month)
