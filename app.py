import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Financial Risk Dashboard", layout="wide")

st.title(" Quantitative Risk Analysis Dashboard")
st.markdown("Analyze any stock's risk profile, run Monte Carlo simulations, and view historical drawdowns.")

# --- SIDEBAR INPUTS ---
st.sidebar.header("Configuration")
ticker = st.sidebar.text_input("Stock Ticker", value="AAPL").upper()
market_ticker = st.sidebar.text_input("Market Ticker", value="^GSPC").upper()
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2020-01-01"))
simulations = st.sidebar.slider("Monte Carlo Simulations", min_value=100, max_value=2000, value=500)
forecast_days = st.sidebar.slider("Forecast Days", min_value=30, max_value=365, value=252)

# --- FUNCTIONS ---
@st.cache_data
def fetch_data(stock, market, start):
    # FIX: Add error handling for empty downloads
    data = yf.download([stock, market], start=start, auto_adjust=True)['Close']
    
    if data.empty:
        return pd.DataFrame(), pd.DataFrame() # Return empty if download fails
        
    returns = data.pct_change().dropna()
    return data, returns

def calculate_metrics(returns, stock_col, market_col, rf_rate=0.04):
    stock_ret = returns[stock_col]
    market_ret = returns[market_col]
    
    # Linear Regression
    covariance = np.cov(stock_ret, market_ret)[0, 1]
    market_variance = np.var(market_ret)
    beta = covariance / market_variance
    
    ann_stock_ret = stock_ret.mean() * 252
    ann_market_ret = market_ret.mean() * 252
    alpha = ann_stock_ret - (rf_rate + beta * (ann_market_ret - rf_rate))
    
    correlation = np.corrcoef(stock_ret, market_ret)[0, 1]
    r_squared = correlation ** 2
    
    std_dev = stock_ret.std() * np.sqrt(252)
    sharpe = (ann_stock_ret - rf_rate) / std_dev
    
    var_95 = norm.ppf(0.05, stock_ret.mean(), stock_ret.std())
    
    cum_returns = (1 + stock_ret).cumprod()
    days = (returns.index[-1] - returns.index[0]).days
    cagr = (cum_returns.iloc[-1])**(365.25/days) - 1
    
    running_max = cum_returns.cummax()
    drawdown = (cum_returns - running_max) / running_max
    max_mdd = drawdown.min()
    
    return {
        "Beta": beta, "Alpha": alpha, "R_Squared": r_squared,
        "Sharpe": sharpe, "VaR_95": var_95, "CAGR": cagr,
        "Max_Drawdown": max_mdd, "Drawdown_Series": drawdown
    }

def run_monte_carlo(stock_returns, days, sims, start_price):
    mu = stock_returns.mean()
    sigma = stock_returns.std()
    
    sim_results = np.zeros((days, sims))
    sim_results[0] = start_price
    
    for t in range(1, days):
        random_shock = np.random.normal(0, 1, sims)
        drift = (mu - 0.5 * sigma**2)
        sim_results[t] = sim_results[t-1] * np.exp(drift + sigma * random_shock)
        
    return sim_results

# --- MAIN APP LOGIC ---
if st.sidebar.button("Run Analysis"):
    try:
        with st.spinner("Downloading Data & Crunching Numbers..."):
            prices, returns = fetch_data(ticker, market_ticker, start_date)
            
            # --- ERROR CHECK: DATA EXISTS? ---
            if prices.empty or returns.empty:
                st.error(f"❌ No data found for ticker '{ticker}' or '{market_ticker}'. Please check the spelling or try an older date.")
                st.stop() # Stop execution here so it doesn't crash later

            # --- ERROR CHECK: TICKER IN DATA? ---
            if ticker not in prices.columns:
                 st.error(f"❌ Could not find specific data for '{ticker}'. It might be delisted.")
                 st.stop()
            
            # If we pass checks, run the math
            current_price = prices[ticker].iloc[-1]
            metrics = calculate_metrics(returns, ticker, market_ticker)
            
            # --- DISPLAY METRICS ---
            st.subheader(f" Risk Profile: {ticker}")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("CAGR (Growth)", f"{metrics['CAGR']:.2%}")
            col2.metric("Max Drawdown (Crash)", f"{metrics['Max_Drawdown']:.2%}")
            col3.metric("Sharpe Ratio", f"{metrics['Sharpe']:.2f}")
            col4.metric("Beta (Volatility)", f"{metrics['Beta']:.2f}")
            
            col5, col6, col7, col8 = st.columns(4)
            col5.metric("Alpha (Skill)", f"{metrics['Alpha']:.2%}")
            col6.metric("R-Squared (Reliability)", f"{metrics['R_Squared']:.2%}")
            col7.metric("Daily VaR (95%)", f"{metrics['VaR_95']:.2%}")
            col8.metric("Current Price", f"${current_price:.2f}")

            st.markdown("---")

            # --- CHARTS ---
            tab1, tab2 = st.tabs([" Monte Carlo Simulation", " Historical Drawdown"])
            
            with tab1:
                st.subheader(f"Projecting {forecast_days} Days into the Future")
                sim_data = run_monte_carlo(returns[ticker], forecast_days, simulations, current_price)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot(sim_data, alpha=0.1, color='blue')
                ax.set_title(f"{simulations} Simulated Scenarios for {ticker}")
                ax.set_xlabel("Days")
                ax.set_ylabel("Price ($)")
                st.pyplot(fig)
                
            with tab2:
                st.subheader("Visualizing the Pain")
                fig2, ax2 = plt.subplots(figsize=(10, 5))
                metrics['Drawdown_Series'].plot(ax=ax2, color='red', alpha=0.6)
                ax2.fill_between(metrics['Drawdown_Series'].index, metrics['Drawdown_Series'], color='red', alpha=0.3)
                ax2.set_title("Historical Drawdown %")
                st.pyplot(fig2)

    except Exception as e:
        st.error(f"An error occurred: {e}")
else:
    st.info("👈 Enter a ticker in the sidebar and click 'Run Analysis'")