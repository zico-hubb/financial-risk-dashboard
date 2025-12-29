import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import norm
import datetime

# --- CONFIGURATION ---
STOCK_TICKER = 'BTC-USD'   # The stock you want to analyze
MARKET_TICKER = '^GSPC'    # S&P 500 Index (The Market)
START_DATE = '2020-01-01'  # 4-5 Years of data is best for beta
RISK_FREE_RATE = 0.04      # Approximate 10-year Treasury Yield (4%)

def fetch_data(stock, market, start):
    """Downloads data for the stock and the market index."""
    print(f"Downloading data for {stock} and {market}...")
    
    # FIX: Use auto_adjust=True and select 'Close' column
    # This prevents the KeyError 'Adj Close' with newer yfinance versions
    data = yf.download([stock, market], start=start, auto_adjust=True)['Close']
    
    # Calculate Daily Returns (Percentage Change)
    returns = data.pct_change().dropna()
    return data, returns

def calculate_metrics(returns, stock_col, market_col, rf_rate):
    """Calculates Beta, Alpha, R-Squared, Sharpe, VaR, CAGR, Max Drawdown."""
    
    # Separate series
    stock_ret = returns[stock_col]
    market_ret = returns[market_col]
    
    # 1. BETA & ALPHA & R-SQUARED (Linear Regression Logic)
    covariance = np.cov(stock_ret, market_ret)[0, 1]
    market_variance = np.var(market_ret)
    beta = covariance / market_variance
    
    # Annualize returns for Alpha calc
    ann_stock_ret = stock_ret.mean() * 252
    ann_market_ret = market_ret.mean() * 252
    
    # CAPM Alpha
    alpha = ann_stock_ret - (rf_rate + beta * (ann_market_ret - rf_rate))
    
    # R-Squared (Correlation^2)
    correlation = np.corrcoef(stock_ret, market_ret)[0, 1]
    r_squared = correlation ** 2
    
    # 2. SHARPE RATIO
    std_dev = stock_ret.std() * np.sqrt(252) # Annualized Volatility
    sharpe = (ann_stock_ret - rf_rate) / std_dev
    
    # 3. VALUE AT RISK (VaR) - 95% Confidence
    # Parametric method: Mean - (1.65 * Std Dev)
    var_95 = norm.ppf(0.05, stock_ret.mean(), stock_ret.std())
    
    # 4. CAGR (Geometric Mean)
    days = (returns.index[-1] - returns.index[0]).days
    years = days / 365.25
    # Use cumulative product of returns to get total growth
    cum_returns = (1 + stock_ret).cumprod()
    cagr = (cum_returns.iloc[-1])**(1/years) - 1
    
    # 5. MAXIMUM DRAWDOWN
    running_max = cum_returns.cummax()
    drawdown = (cum_returns - running_max) / running_max
    max_mdd = drawdown.min()
    
    return {
        "Beta": beta,
        "Alpha": alpha,
        "R_Squared": r_squared,
        "Sharpe": sharpe,
        "VaR_95": var_95, # Daily VaR
        "CAGR": cagr,
        "Max_Drawdown": max_mdd,
        "Drawdown_Series": drawdown
    }

def run_monte_carlo(stock_returns, days=252, simulations=1000, start_price=100):
    """Runs a Monte Carlo simulation for future price prediction."""
    mu = stock_returns.mean()
    sigma = stock_returns.std()
    
    # Simulation matrix: [Days, Simulations]
    simulation_results = np.zeros((days, simulations))
    simulation_results[0] = start_price
    
    for t in range(1, days):
        # Geometric Brownian Motion Formula
        random_shock = np.random.normal(0, 1, simulations)
        drift = (mu - 0.5 * sigma**2)
        
        simulation_results[t] = simulation_results[t-1] * np.exp(drift + sigma * random_shock)
        
    return simulation_results

def create_pdf_report(metrics, sim_data, drawdown_series, ticker):
    """Generates a professional PDF report with charts."""
    filename = f"{ticker}_Financial_Analysis.pdf"
    
    with PdfPages(filename) as pdf:
        
        # --- PAGE 1: METRICS SUMMARY ---
        plt.figure(figsize=(10, 6))
        plt.axis('off')
        
        text = f"FINANCIAL RISK ANALYSIS REPORT: {ticker}\n"
        text += "-" * 50 + "\n\n"
        text += f"1. ANNUAL CAGR:        {metrics['CAGR']:.2%}\n"
        text += f"   (True annual growth speed)\n\n"
        
        text += f"2. MAX DRAWDOWN:       {metrics['Max_Drawdown']:.2%}\n"
        text += f"   (Worst crash from peak to trough)\n\n"
        
        text += f"3. SHARPE RATIO:       {metrics['Sharpe']:.2f}\n"
        text += f"   (Score > 1.0 is Good, > 2.0 is Excellent)\n\n"
        
        text += f"4. BETA (vs S&P500):   {metrics['Beta']:.2f}\n"
        text += f"   (1.0 = Market, >1.0 = Aggressive)\n\n"
        
        text += f"5. R-SQUARED:          {metrics['R_Squared']:.2%}\n"
        text += f"   (Reliability of the Beta)\n\n"
        
        text += f"6. JENSEN'S ALPHA:     {metrics['Alpha']:.2%}\n"
        text += f"   (Excess return due to skill)\n\n"
        
        text += f"7. VaR (Daily 95%):    {metrics['VaR_95']:.2%}\n"
        text += f"   (Worst expected daily loss 95% of time)\n"
        
        plt.text(0.1, 0.9, text, fontsize=12, family='monospace', va='top')
        plt.title(f"Quantitative Risk Profile: {ticker}")
        pdf.savefig()
        plt.close()
        
        # --- PAGE 2: MONTE CARLO VISUALIZATION ---
        plt.figure(figsize=(10, 6))
        plt.plot(sim_data)
        plt.title(f"Monte Carlo Simulation: Next 252 Trading Days ({sim_data.shape[1]} Runs)")
        plt.xlabel("Days into Future")
        plt.ylabel("Hypothetical Price")
        plt.grid(True, alpha=0.3)
        pdf.savefig()
        plt.close()

        # --- PAGE 3: DRAWDOWN VISUALIZATION ---
        plt.figure(figsize=(10, 6))
        drawdown_series.plot(color='red', alpha=0.6)
        plt.fill_between(drawdown_series.index, drawdown_series, color='red', alpha=0.3)
        plt.title(f"Historical Drawdown (The 'Pain' Chart)")
        plt.ylabel("Percentage from Peak")
        plt.grid(True, alpha=0.3)
        pdf.savefig()
        plt.close()
        
    print(f"Report generated successfully: {filename}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. Get Data
    try:
        prices, returns = fetch_data(STOCK_TICKER, MARKET_TICKER, START_DATE)
        
        # 2. Run Calc
        # Get the latest actual price to start the simulation
        current_price = prices[STOCK_TICKER].iloc[-1]
        metrics = calculate_metrics(returns, STOCK_TICKER, MARKET_TICKER, RISK_FREE_RATE)
        
        # 3. Run Monte Carlo
        print("Running Monte Carlo Simulation...")
        sim_data = run_monte_carlo(returns[STOCK_TICKER], days=252, simulations=1000, start_price=current_price)
        
        # 4. Generate PDF
        create_pdf_report(metrics, sim_data, metrics['Drawdown_Series'], STOCK_TICKER)
        
    except Exception as e:
        print(f"An error occurred: {e}")