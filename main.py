"""
NiftyQuantSignals: F&O StatArb Master Pipeline
================================================
1. Filters Nifty 500 to the highly liquid F&O Universe.
2. Identifies Cointegrated Pairs strictly within identical sectors.
3. Backtests a Z-Score Mean Reversion strategy (Rolling OLS).
4. Generates a Master Report and a "Holy Grail" Deployment List.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
from tqdm import tqdm
import warnings

# Suppress warnings for cleaner terminal output
warnings.filterwarnings('ignore')

# ==========================================
# 1. PARAMETERS & CONFIGURATION
# ==========================================
CORR_THRESHOLD = 0.80      # Minimum Pearson correlation
COINT_THRESHOLD = 0.05     # Maximum p-value for cointegration
LOOKBACK = 60              # Days for Rolling OLS Beta
Z_ENTRY = 2.0              # Z-Score entry threshold
Z_EXIT = 0.5               # Z-Score exit threshold
TC = 0.0015                # 0.15% Transaction Cost per leg (0.30% round trip)

# ==========================================
# 2. DATA INGESTION & F&O FILTER
# ==========================================
print("Loading historical data and sector maps...")
prices = pd.read_csv('Nifty500_10Yr_Historical.csv', index_col='Date', parse_dates=True)
prices = prices.ffill().dropna(axis=1, thresh=len(prices)*0.8)

sectors_df = pd.read_csv('Nifty500_with_Sectors.csv')
sectors_df['Ticker'] = sectors_df['SEM_TRADING_SYMBOL'].astype(str) + '.NS'

# 🛡️ THE F&O REALITY CHECK FILTER (NSE Liquid Universe)
APPROVED_FNO_TICKERS = {
    "AARTIIND.NS", "ABB.NS", "ABBOTINDIA.NS", "ABCAPITAL.NS", "ABFRL.NS", "ACC.NS",
    "ADANIENT.NS", "ADANIPORTS.NS", "ALKEM.NS", "AMBUJACEM.NS", "APOLLOHOSP.NS",
    "APOLLOTYRE.NS", "ASHOKLEY.NS", "ASIANPAINT.NS", "ASTRAL.NS", "ATUL.NS", "AUBANK.NS",
    "AUROPHARMA.NS", "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJAJFINSV.NS", "BAJFINANCE.NS",
    "BALKRISIND.NS", "BALRAMCHIN.NS", "BANDHANBNK.NS", "BANKBARODA.NS", "BATAINDIA.NS",
    "BEL.NS", "BERGEPAINT.NS", "BHARATFORG.NS", "BHARTIARTL.NS", "BHEL.NS", "BIOCON.NS",
    "BOSCHLTD.NS", "BPCL.NS", "BRITANNIA.NS", "CANBK.NS", "CANFINHOME.NS", "CHAMBLFERT.NS",
    "CHOLAFIN.NS", "CIPLA.NS", "COALINDIA.NS", "COFORGE.NS", "COLPAL.NS", "CONCOR.NS",
    "COROMANDEL.NS", "CROMPTON.NS", "CUB.NS", "CUMMINSIND.NS", "DABUR.NS", "DALBHARAT.NS",
    "DEEPAKNTR.NS", "DIVISLAB.NS", "DIXON.NS", "DLF.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "ESCORTS.NS", "EXIDEIND.NS", "FEDERALBNK.NS", "GAIL.NS", "GLENMARK.NS", "GMRINFRA.NS",
    "GODREJCP.NS", "GODREJPROP.NS", "GRANULES.NS", "GRASIM.NS", "GUJGASLTD.NS", "HAL.NS",
    "HAVELLS.NS", "HCLTECH.NS", "HDFCAMC.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HEROMOTOCO.NS",
    "HINDALCO.NS", "HINDCOPPER.NS", "HINDPETRO.NS", "HINDUNILVR.NS", "ICICIBANK.NS",
    "ICICIGI.NS", "ICICIPRULI.NS", "IDEA.NS", "IDFCFIRSTB.NS", "IEX.NS", "IGL.NS",
    "INDHOTEL.NS", "INDIAMART.NS", "INDIGO.NS", "INDUSINDBK.NS", "INDUSTOWER.NS", "INFY.NS",
    "IOC.NS", "IPCALAB.NS", "IRCTC.NS", "ITC.NS", "JINDALSTEL.NS", "JKCEMENT.NS",
    "JSWSTEEL.NS", "JUBLFOOD.NS", "KOTAKBANK.NS", "LALPATHLAB.NS", "LAURUSLABS.NS",
    "LICHSGFIN.NS", "LT.NS", "LTIM.NS", "LTTS.NS", "LUPIN.NS", "M&M.NS", "M&MFIN.NS",
    "MANAPPURAM.NS", "MARICO.NS", "MARUTI.NS", "MCX.NS", "METROPOLIS.NS", "MFSL.NS",
    "MGL.NS", "MOTHERSON.NS", "MPHASIS.NS", "MRF.NS", "MUTHOOTFIN.NS", "NATIONALUM.NS",
    "NAUKRI.NS", "NAVINFLUOR.NS", "NESTLEIND.NS", "NMDC.NS", "NTPC.NS", "OBEROIRLTY.NS",
    "OFSS.NS", "ONGC.NS", "PAGEIND.NS", "PEL.NS", "PERSISTENT.NS", "PETRONET.NS", "PFC.NS",
    "PIDILITIND.NS", "PIIND.NS", "PNB.NS", "POLYCAB.NS", "POWERGRID.NS", "PVRINOX.NS",
    "RAMCOCEM.NS", "RBLBANK.NS", "RECLTD.NS", "RELIANCE.NS", "SAIL.NS", "SBICARD.NS",
    "SBILIFE.NS", "SBIN.NS", "SHREECEM.NS", "SHRIRAMFIN.NS", "SIEMENS.NS", "SRF.NS",
    "SUNPHARMA.NS", "SUNTV.NS", "SYNGENE.NS", "TATACHEM.NS", "TATACOMM.NS", "TATACONSUM.NS",
    "TATAMOTORS.NS", "TATAPOWER.NS", "TATASTEEL.NS", "TCS.NS", "TECHM.NS", "TITAN.NS",
    "TORNTPHARM.NS", "TRENT.NS", "TVSMOTOR.NS", "UBL.NS", "ULTRACEMCO.NS", "UPL.NS",
    "VEDL.NS", "VOLTAS.NS", "WIPRO.NS", "ZEEL.NS", "ZYDUSLIFE.NS"
}

# Map Tickers to Sectors (Keeping ONLY F&O stocks present in the price data)
valid_tickers = [t for t in sectors_df['Ticker'] if t in prices.columns and t in APPROVED_FNO_TICKERS]
prices = prices[valid_tickers]
sectors_df = sectors_df[sectors_df['Ticker'].isin(valid_tickers)]
print(f"Universe filtered down to {len(valid_tickers)} highly liquid F&O stocks.")

# ==========================================
# 3. VECTORIZED SPREAD & BACKTEST ENGINE
# ==========================================
def run_stat_arb_backtest(y, x):
    """Calculates Rolling OLS, Z-Score, and Strategy KPIs for a single pair."""
    y_val, x_val = np.log(y.values), np.log(x.values)
    n = len(y_val)
    betas, spreads = np.full(n, np.nan), np.full(n, np.nan)

    # Calculate Rolling Beta & Spread
    for i in range(LOOKBACK, n):
        y_win, x_win = y_val[i-LOOKBACK:i], x_val[i-LOOKBACK:i]
        X_const = np.column_stack((np.ones(LOOKBACK), x_win))
        try:
            # Fast Linear Regression
            beta_vec = np.linalg.inv(X_const.T @ X_const) @ X_const.T @ y_win
            alpha, beta = beta_vec[0], beta_vec[1]
            betas[i] = beta
            spreads[i] = y_val[i] - (beta * x_val[i] + alpha)
        except np.linalg.LinAlgError:
            continue

    spread_ts, beta_ts = pd.Series(spreads, index=y.index), pd.Series(betas, index=y.index)

    # Z-Score
    zscore = (spread_ts - spread_ts.rolling(LOOKBACK).mean()) / spread_ts.rolling(LOOKBACK).std()

    # Signals
    pos = np.zeros(n)
    curr = 0
    z_val = zscore.values

    for i in range(LOOKBACK, n):
        z = z_val[i]
        if np.isnan(z): continue
        if curr == 0:
            if z < -Z_ENTRY: curr = 1     # Long Spread
            elif z > Z_ENTRY: curr = -1   # Short Spread
        elif (curr == 1 and z >= -Z_EXIT) or (curr == -1 and z <= Z_EXIT):
            curr = 0                      # Exit Spread
        pos[i] = curr

    pos_ts = pd.Series(pos, index=y.index)

    # PnL Calculation
    ret_y, ret_x = y.pct_change(), x.pct_change()
    strat_ret = (pos_ts.shift(1) * (ret_y - beta_ts.shift(1) * ret_x)).fillna(0)

    # Costs & KPIs
    trades = pos_ts.diff().abs().fillna(0)
    net_ret = strat_ret - (trades * TC)
    equity = (1 + net_ret).cumprod()

    cagr = (equity.iloc[-1]**(252/n) - 1)
    vol = net_ret.std() * np.sqrt(252)
    sharpe = cagr / vol if vol > 0 else 0
    mdd = ((equity - equity.cummax()) / equity.cummax()).min()

    return {
        "CAGR (%)": round(cagr * 100, 2),
        "Sharpe": round(sharpe, 2),
        "MaxDD (%)": round(mdd * 100, 2),
        "Total Trades": int(trades.sum())
    }

# ==========================================
# 4. MASTER PIPELINE EXECUTION
# ==========================================
master_results = []
grouped = sectors_df.groupby('Sector')

print("\n🚀 Initiating F&O StatArb Scan & Backtest...")

for sector, group in grouped:
    tickers = group['Ticker'].tolist()
    if len(tickers) < 2: continue

    sector_prices = prices[tickers].dropna()
    if sector_prices.empty: continue

    print(f"\nAnalyzing Sector: {sector} ({len(tickers)} stocks)")

    # Step A: Fast Correlation Sieve
    corr_matrix = sector_prices.corr()
    candidates = []
    for i in range(len(tickers)):
        for j in range(i+1, len(tickers)):
            if corr_matrix.iloc[i, j] >= CORR_THRESHOLD:
                candidates.append((tickers[i], tickers[j]))

    if not candidates: continue

    # Step B: Cointegration & Backtest
    for y_sym, x_sym in tqdm(candidates, desc=f"Testing {sector} pairs"):
        try:
            score, pvalue, _ = coint(sector_prices[y_sym], sector_prices[x_sym])
            if pvalue <= COINT_THRESHOLD:
                kpis = run_stat_arb_backtest(sector_prices[y_sym], sector_prices[x_sym])
                master_results.append({
                    "Sector": sector,
                    "Asset Y (Long)": y_sym,
                    "Asset X (Short)": x_sym,
                    "Correlation": round(corr_matrix.loc[y_sym, x_sym], 3),
                    "Coint P-Value": round(pvalue, 4),
                    **kpis
                })
        except Exception:
            continue

# ==========================================
# 5. REPORT GENERATION & HOLY GRAIL FILTER
# ==========================================
if master_results:
    results_df = pd.DataFrame(master_results)
    results_df = results_df.sort_values(by=['Sector', 'Sharpe'], ascending=[True, False])

    # Save the Raw Master Report
    results_df.to_csv("Nifty_FnO_StatArb_Master_Report.csv", index=False)
    print("\n✅ Initial Analysis Complete!")
    print(f"Discovered and backtested {len(results_df)} valid F&O cointegrated pairs.")

    # ---------------------------------------------------------
    # 🏆 THE "HOLY GRAIL" FILTER (Institutional Deployment)
    # ---------------------------------------------------------
    holy_grail_df = results_df[
        (results_df['Sharpe'] > 1.5) &
        (results_df['MaxDD (%)'] >= -15.0) &
        (results_df['Total Trades'] >= 20)
    ]

    if not holy_grail_df.empty:
        holy_grail_df.to_csv("Nifty_FnO_Holy_Grail_Pairs.csv", index=False)

        print("\n" + "="*60)
        print(" 🎯 HOLY GRAIL PAIRS IDENTIFIED (READY FOR PRODUCTION)")
        print("="*60)
        print(f"Found {len(holy_grail_df)} pairs meeting strict Institutional criteria.")
        print("Criteria: Sharpe > 1.5 | Max Drawdown > -15% | Trades > 20\n")

        print(holy_grail_df[['Sector', 'Asset Y (Long)', 'Asset X (Short)', 'Sharpe', 'MaxDD (%)', 'Total Trades']].to_string(index=False))
        print("\n📂 Saved deployment list to: Nifty_FnO_Holy_Grail_Pairs.csv")
        print("📂 Saved master research to: Nifty_FnO_StatArb_Master_Report.csv")
    else:
        print("\n⚠️ No pairs met the strict 'Holy Grail' deployment criteria.")
        print("📂 Saved master research to: Nifty_FnO_StatArb_Master_Report.csv")
else:
    print("\n⚠️ No cointegrated pairs found meeting the correlation and cointegration thresholds.")