import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_orderbook_data(asset, start_price, n_samples=10000, is_train=True):
    """Generate realistic order book data for a cryptocurrency asset"""
    
    # Generate timestamps at 1-second intervals
    start_time = datetime(2024, 1, 1, 9, 0, 0)
    timestamps = [start_time + timedelta(seconds=i) for i in range(n_samples)]
    
    # Price evolution with realistic volatility
    returns = np.random.normal(0, 0.001, n_samples)  # 0.1% per second volatility
    prices = [start_price]
    for i in range(1, n_samples):
        prices.append(prices[-1] * (1 + returns[i]))
    
    data = []
    
    for i, (timestamp, price) in enumerate(zip(timestamps, prices)):
        # Generate bid/ask spread (0.01% to 0.05%)
        spread_pct = np.random.uniform(0.0001, 0.0005)
        spread = price * spread_pct
        
        mid_price = price
        best_bid = mid_price - spread/2
        best_ask = mid_price + spread/2
        
        # Generate 5 levels of order book
        bid_prices = []
        ask_prices = []
        bid_volumes = []
        ask_volumes = []
        
        for level in range(1, 6):
            # Bid prices decrease with level
            bid_price = best_bid - (level-1) * spread * 0.1
            bid_prices.append(bid_price)
            
            # Ask prices increase with level
            ask_price = best_ask + (level-1) * spread * 0.1
            ask_prices.append(ask_price)
            
            # Volume decreases with level (exponential decay)
            base_volume = np.random.exponential(100)
            bid_volume = base_volume * np.exp(-0.3 * (level-1))
            ask_volume = base_volume * np.exp(-0.3 * (level-1))
            
            bid_volumes.append(bid_volume)
            ask_volumes.append(ask_volume)
        
        row = {
            'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'mid_price': mid_price
        }
        
        # Add bid prices and volumes
        for j in range(5):
            row[f'bid_price{j+1}'] = bid_prices[j]
            row[f'bid_volume{j+1}'] = bid_volumes[j]
        
        # Add ask prices and volumes
        for j in range(5):
            row[f'ask_price{j+1}'] = ask_prices[j]
            row[f'ask_volume{j+1}'] = ask_volumes[j]
        
        # Add implied volatility label only for ETH training data
        if asset == 'ETH' and is_train:
            # Generate realistic IV based on recent price movements
            if i >= 60:  # Need at least 60 seconds of history
                recent_returns = returns[max(0, i-60):i+1]
                realized_vol = np.std(recent_returns) * np.sqrt(86400)  # Annualized
                # IV is typically 20-50% higher than realized vol
                iv = realized_vol * np.random.uniform(1.2, 1.5)
                # Add some noise and trends
                if i >= 600:  # 10 minutes of history
                    trend = np.mean([data[k]['label'] for k in range(max(0, i-600), i) if 'label' in data[k]])
                    iv = 0.7 * iv + 0.3 * trend + np.random.normal(0, realized_vol * 0.1)
                row['label'] = max(0.001, iv)  # Ensure positive IV
            else:
                row['label'] = np.random.uniform(0.15, 0.35)  # Initial IV
        
        data.append(row)
    
    return pd.DataFrame(data)

# Create directories
os.makedirs('train', exist_ok=True)
os.makedirs('test', exist_ok=True)

# Generate training data
print("Generating training data...")
eth_train = generate_orderbook_data('ETH', 2000, 20000, is_train=True)
btc_train = generate_orderbook_data('BTC', 45000, 20000, is_train=False)
sol_train = generate_orderbook_data('SOL', 100, 20000, is_train=False)

# Generate test data (without labels)
print("Generating test data...")
eth_test = generate_orderbook_data('ETH', 2100, 5000, is_train=False)

# Save training data
eth_train.to_csv('train/ETH.csv', index=False)
btc_train.to_csv('train/BTC.csv', index=False)
sol_train.to_csv('train/SOL.csv', index=False)

# Save test data
eth_test.to_csv('test/ETH.csv', index=False)

# Create sample submission
submission_data = {
    'timestamp': range(1, len(eth_test) + 1),
    'labels': np.random.uniform(0.15, 0.35, len(eth_test))
}
submission_df = pd.DataFrame(submission_data)
submission_df.to_csv('submission.csv', index=False)

print("Sample data generation completed!")
print(f"Training files created: train/ETH.csv ({len(eth_train)} rows)")
print(f"Training files created: train/BTC.csv ({len(btc_train)} rows)")
print(f"Training files created: train/SOL.csv ({len(sol_train)} rows)")
print(f"Test file created: test/ETH.csv ({len(eth_test)} rows)")
print(f"Sample submission created: submission.csv ({len(submission_df)} rows)")