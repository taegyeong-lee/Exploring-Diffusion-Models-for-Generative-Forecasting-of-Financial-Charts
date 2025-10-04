import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime, timedelta
import os
import time
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class BinanceFuturesChart:
    def __init__(self, symbol='BTCUSDT'):
        self.symbol = symbol
        self.base_url = 'https://fapi.binance.com'
        
    def fetch_all_klines(self, interval='4h', start_date='2022-01-01', end_date=None):
        endpoint = f'{self.base_url}/fapi/v1/klines'
        
        start_time = int(pd.Timestamp(start_date).timestamp() * 1000)
        if end_date:
            end_time = int(pd.Timestamp(end_date).timestamp() * 1000)
        else:
            end_time = int(pd.Timestamp.now().timestamp() * 1000)
        
        all_data = []
        current_start = start_time
        
        print(f"Collecting data from {start_date} to {end_date if end_date else 'now'}")
        
        while current_start < end_time:
            params = {
                'symbol': self.symbol,
                'interval': interval,
                'startTime': current_start,
                'endTime': end_time,
                'limit': 1000
            }
            
            try:
                response = requests.get(endpoint, params=params)
                response.raise_for_status()
                data = response.json()
                
                if not data:
                    break
                
                all_data.extend(data)
                
                current_start = data[-1][0] + 1
                
                if len(all_data) % 5000 == 0:
                    print(f"  Successfully collected {len(all_data)} candles...")

                time.sleep(0.1)
                
            except requests.exceptions.RequestException as e:
                print(f"API Error: {e}")
                break
        
        if not all_data:
            return None
        
        df = pd.DataFrame(all_data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
        
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        df.set_index('timestamp', inplace=True)
        
        df = df[~df.index.duplicated(keep='first')]
        
        print(f"Successfully collected {len(df)} candles in total")
        return df
    
    def calculate_sma(self, df, period):
        return df['close'].rolling(window=period).mean()
    
    def calculate_rsi(self, df, period=14):
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def calculate_macd(self, df, fast=12, slow=26, signal=9):
        exp1 = df['close'].ewm(span=fast, adjust=False).mean()
        exp2 = df['close'].ewm(span=slow, adjust=False).mean()
        
        macd_line = exp1 - exp2
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
    
    def create_single_chart(self, df, end_idx, window=50, save_dir='charts', 
                           include_box=False, price_change_from_base=None, base_idx=None):
        start_idx = max(0, end_idx - window + 1)
        plot_df = df.iloc[start_idx:end_idx + 1].copy()
        
        if len(plot_df) < 20: 
            return None
        
        df_temp = df.iloc[:end_idx + 1].copy()
        df_temp['SMA5'] = self.calculate_sma(df_temp, 5)
        df_temp['SMA90'] = self.calculate_sma(df_temp, 90)
        df_temp['RSI'] = self.calculate_rsi(df_temp)
        macd, signal, _ = self.calculate_macd(df_temp)
        
        plot_df['SMA5'] = df_temp['SMA5'].iloc[start_idx:end_idx + 1]
        plot_df['SMA90'] = df_temp['SMA90'].iloc[start_idx:end_idx + 1]
        
        fig = plt.figure(figsize=(5.12, 5.12))
        fig.patch.set_facecolor('white')
        
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.02)
        ax = fig.add_subplot(gs[0])
        ax_vol = fig.add_subplot(gs[1], sharex=ax)
        
        for i, (idx, row) in enumerate(plot_df.iterrows()):
            color = 'green' if row['close'] >= row['open'] else 'red'
            
            height = abs(row['close'] - row['open'])
            bottom = min(row['close'], row['open'])
            
            ax.add_patch(patches.Rectangle((i, bottom), 0.8, height,
                                          linewidth=0, edgecolor=color,
                                          facecolor=color, alpha=0.8))
            
            ax.plot([i, i], [row['low'], row['high']], 
                   color=color, linewidth=1, alpha=0.8)
            
            vol_color = 'green' if row['close'] >= row['open'] else 'red'
            ax_vol.bar(i, row['volume'], width=0.8, color=vol_color, alpha=0.5)
        
        if 'SMA5' in plot_df.columns:
            sma5_valid = plot_df['SMA5'].dropna()
            if len(sma5_valid) > 0:
                x_indices = [i for i, val in enumerate(plot_df['SMA5']) if not pd.isna(val)]
                ax.plot(x_indices, sma5_valid, 
                       label='MA5', color='blue', linewidth=1.5, alpha=0.7)
        
        if 'SMA90' in plot_df.columns:
            sma90_valid = plot_df['SMA90'].dropna()
            if len(sma90_valid) > 0:
                x_indices = [i for i, val in enumerate(plot_df['SMA90']) if not pd.isna(val)]
                ax.plot(x_indices, sma90_valid, 
                       label='MA90', color='orange', linewidth=1.5, alpha=0.7)
        
        if include_box and price_change_from_base is not None:
            if price_change_from_base <= -2:
                box_color = 'blue'
            elif price_change_from_base >= 2:
                box_color = 'red'
            else:
                box_color = 'black'
            
            box_size = 0.08 
            box = patches.Rectangle((0.88, 0.88), box_size, box_size, 
                                   transform=ax.transAxes,
                                   facecolor=box_color, 
                                   edgecolor='black',
                                   linewidth=1,
                                   alpha=0.8)
            ax.add_patch(box)
        
        ax.set_ylabel('Price (USDT)', fontsize=9)
        ax.legend(loc='upper left', fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_xticklabels([])
        
        ax_vol.set_ylabel('Volume', fontsize=8)
        ax_vol.grid(True, alpha=0.3)
        
        max_vol = plot_df['volume'].max()
        if max_vol > 1e6:
            ax_vol.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
        elif max_vol > 1e3:
            ax_vol.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e3:.1f}K'))
        
        tick_indices = range(0, len(plot_df), max(1, len(plot_df)//5))
        ax_vol.set_xticks(tick_indices)
        ax_vol.set_xticklabels([plot_df.index[i].strftime('%m/%d') 
                               for i in tick_indices], rotation=45, fontsize=7)
        
        ax.set_xlim(-1, len(plot_df))
        ax_vol.set_xlim(-1, len(plot_df))
        
        y_margin = (plot_df['high'].max() - plot_df['low'].min()) * 0.1
        ax.set_ylim(plot_df['low'].min() - y_margin, 
                   plot_df['high'].max() + y_margin)
        
        plt.tight_layout()
        
        current_data = df.iloc[end_idx]
        start_time = plot_df.index[0].strftime('%Y%m%d_%H%M')
        end_time = plot_df.index[-1].strftime('%Y%m%d_%H%M')
        current_rsi = round(df_temp['RSI'].iloc[-1], 2) if not pd.isna(df_temp['RSI'].iloc[-1]) else 0
        current_macd = round(macd.iloc[-1], 2) if not pd.isna(macd.iloc[-1]) else 0
        
        if include_box and base_idx is not None:
            filename = f"{self.symbol}_{start_time}_to_{end_time}_RSI{current_rsi}_MACD{current_macd}_from{base_idx}.png"
        else:
            filename = f"{self.symbol}_{start_time}_to_{end_time}_RSI{current_rsi}_MACD{current_macd}.png"
        
        filepath = os.path.join(save_dir, filename)
        
        os.makedirs(save_dir, exist_ok=True)
        
        plt.savefig(filepath, dpi=100, facecolor='white', edgecolor='none',
                   bbox_inches=None, pad_inches=0)
        plt.close()
        
        return filepath
    
    def generate_sequential_charts_for_parquet(self, start_date='2022-01-01', end_date=None, 
                                              interval='4h', window=50, step=1, save_dir='charts'):
        df = self.fetch_all_klines(interval=interval, start_date=start_date, end_date=end_date)
        
        if df is None:
            print("Error")
            return
        
        input_dir = os.path.join(save_dir, 'input')
        edited_dir = os.path.join(save_dir, 'edited')
        os.makedirs(input_dir, exist_ok=True)
        os.makedirs(edited_dir, exist_ok=True)
        
        min_required = 90 + window
        
        print("Starting chart generation...")
        print(f"A total of {(len(df) - min_required - 2) // step} chart pairs will be generated")
        
        chart_count = 0
        
        for i in range(min_required - 1, len(df) - 3, step):  # -3 to ensure we have n+3
            input_filepath = self.create_single_chart_indexed(
                df, i, window=window, save_dir=input_dir, 
                include_box=False, index=chart_count
            )
            
            base_close = df.iloc[i]['close']
            future_close = df.iloc[i + 3]['close']
            price_change = ((future_close - base_close) / base_close) * 100
            
            edited_filepath = self.create_single_chart_indexed(
                df, i + 3, window=window, save_dir=edited_dir,
                include_box=True, price_change_from_base=price_change, 
                base_idx=i, index=chart_count
            )
            
            if input_filepath and edited_filepath:
                chart_count += 1
                if chart_count % 100 == 0:
                    print(f"{chart_count}")
        
        return chart_count
    
    def create_single_chart_indexed(self, df, end_idx, window=50, save_dir='charts', 
                                   include_box=False, price_change_from_base=None, 
                                   base_idx=None, index=None):
        start_idx = max(0, end_idx - window + 1)
        plot_df = df.iloc[start_idx:end_idx + 1].copy()
        
        if len(plot_df) < 20:
            return None
        
        df_temp = df.iloc[:end_idx + 1].copy()
        df_temp['SMA5'] = self.calculate_sma(df_temp, 5)
        df_temp['SMA90'] = self.calculate_sma(df_temp, 90)
        df_temp['RSI'] = self.calculate_rsi(df_temp)
        macd, signal, _ = self.calculate_macd(df_temp)
        
        plot_df['SMA5'] = df_temp['SMA5'].iloc[start_idx:end_idx + 1]
        plot_df['SMA90'] = df_temp['SMA90'].iloc[start_idx:end_idx + 1]
        
        fig = plt.figure(figsize=(5.12, 5.12))
        fig.patch.set_facecolor('white')
        
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.02)
        ax = fig.add_subplot(gs[0])
        ax_vol = fig.add_subplot(gs[1], sharex=ax)
        
        for i, (idx, row) in enumerate(plot_df.iterrows()):
            color = 'green' if row['close'] >= row['open'] else 'red'
            
            height = abs(row['close'] - row['open'])
            bottom = min(row['close'], row['open'])
            
            ax.add_patch(patches.Rectangle((i, bottom), 0.8, height,
                                          linewidth=0, edgecolor=color,
                                          facecolor=color, alpha=0.8))
            
            ax.plot([i, i], [row['low'], row['high']], 
                   color=color, linewidth=1, alpha=0.8)
            
            vol_color = 'green' if row['close'] >= row['open'] else 'red'
            ax_vol.bar(i, row['volume'], width=0.8, color=vol_color, alpha=0.5)
        
        if 'SMA5' in plot_df.columns:
            sma5_valid = plot_df['SMA5'].dropna()
            if len(sma5_valid) > 0:
                x_indices = [i for i, val in enumerate(plot_df['SMA5']) if not pd.isna(val)]
                ax.plot(x_indices, sma5_valid, 
                       label='MA5', color='blue', linewidth=1.5, alpha=0.7)
        
        if 'SMA90' in plot_df.columns:
            sma90_valid = plot_df['SMA90'].dropna()
            if len(sma90_valid) > 0:
                x_indices = [i for i, val in enumerate(plot_df['SMA90']) if not pd.isna(val)]
                ax.plot(x_indices, sma90_valid, 
                       label='MA90', color='orange', linewidth=1.5, alpha=0.7)
        
        if include_box and price_change_from_base is not None:
            if price_change_from_base <= -2:
                box_color = 'blue'
            elif price_change_from_base >= 2:
                box_color = 'red'
            else:
                box_color = 'black'
            

            box_size = 0.08
            box = patches.Rectangle((0.88, 0.88), box_size, box_size, 
                                   transform=ax.transAxes,
                                   facecolor=box_color, 
                                   edgecolor='black',
                                   linewidth=1,
                                   alpha=0.8)
            ax.add_patch(box)
        
        ax.set_ylabel('Price (USDT)', fontsize=9)
        ax.legend(loc='upper left', fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_xticklabels([]) 
        
        ax_vol.set_ylabel('Volume', fontsize=8)
        ax_vol.grid(True, alpha=0.3)
        
        max_vol = plot_df['volume'].max()
        if max_vol > 1e6:
            ax_vol.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
        elif max_vol > 1e3:
            ax_vol.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e3:.1f}K'))
        
        tick_indices = range(0, len(plot_df), max(1, len(plot_df)//5))
        ax_vol.set_xticks(tick_indices)
        ax_vol.set_xticklabels([plot_df.index[i].strftime('%m/%d') 
                               for i in tick_indices], rotation=45, fontsize=7)
        
        ax.set_xlim(-1, len(plot_df))
        ax_vol.set_xlim(-1, len(plot_df))
        
        y_margin = (plot_df['high'].max() - plot_df['low'].min()) * 0.1
        ax.set_ylim(plot_df['low'].min() - y_margin, 
                   plot_df['high'].max() + y_margin)
        
        plt.tight_layout()
        
        current_data = df.iloc[end_idx]
        start_time = plot_df.index[0].strftime('%Y%m%d_%H%M')
        end_time = plot_df.index[-1].strftime('%Y%m%d_%H%M')
        current_rsi = round(df_temp['RSI'].iloc[-1], 2) if not pd.isna(df_temp['RSI'].iloc[-1]) else 0
        current_macd = round(macd.iloc[-1], 2) if not pd.isna(macd.iloc[-1]) else 0
        
        if index is not None:
            filename = f"{index:06d}_{self.symbol}_{start_time}_to_{end_time}_RSI{current_rsi}_MACD{current_macd}.png"
        else:
            filename = f"{self.symbol}_{start_time}_to_{end_time}_RSI{current_rsi}_MACD{current_macd}.png"
        
        filepath = os.path.join(save_dir, filename)
        
        os.makedirs(save_dir, exist_ok=True)
        
        plt.savefig(filepath, dpi=100, facecolor='white', edgecolor='none',
                   bbox_inches=None, pad_inches=0)
        plt.close()
        
        return filepath

if __name__ == "__main__":
    chart = BinanceFuturesChart('BTCUSDT')
    chart.generate_sequential_charts_for_parquet(
        start_date='2025-03-02',
        end_date='2025-08-01',
        interval='4h',
        window=40,  
        step=1,  
        save_dir='charts_btc_eval_all'
    )