import os
import re
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import io
import numpy as np
from pathlib import Path
from tqdm import tqdm

class ChartToParquet:
    def __init__(self, charts_dir='charts_btc', output_file='chart_dataset.parquet'):
        self.charts_dir = charts_dir
        self.output_file = output_file
        self.input_files = []
        self.edited_files = []
        self.data_records = []
    
    def parse_filename(self, filename):
        """Extract metadata from filename"""
        # Example: BTCUSDT_20220101_0000_to_20220208_1200_RSI45.23_MACD-123.45.png
        # Or: BTCUSDT_20220101_0000_to_20220208_1200_RSI45.23_MACD-123.45_from139.png
        pattern = r'(\w+)_(\d{8}_\d{4})_to_(\d{8}_\d{4})_RSI([\d.-]+)_MACD([\d.-]+)(?:_from(\d+))?\.png'
        match = re.match(pattern, filename)
        
        if match:
            return {
                'symbol': match.group(1),
                'start_time': match.group(2),
                'end_time': match.group(3),
                'rsi': float(match.group(4)),
                'macd': float(match.group(5)),
                'from_idx': int(match.group(6)) if match.group(6) else None
            }
        return None
    
    def load_chart_files(self):
        """Load chart file lists from input and edited folders"""
        input_path = Path(self.charts_dir) / 'input'
        edited_path = Path(self.charts_dir) / 'edited'
        
        if not input_path.exists() or not edited_path.exists():
            print(f"Error: input or edited folder not found.")
            print(f"Expected: {input_path} and {edited_path}")
            return False
        
        self.input_files = sorted([f for f in input_path.glob('*.png')])
        self.edited_files = sorted([f for f in edited_path.glob('*.png')])
        
        print(f"Input charts: {len(self.input_files)} files")
        print(f"Edited charts: {len(self.edited_files)} files")
        
        return True
    
    def image_to_bytes(self, image_path):
        """Convert an image to raw bytes"""
        with Image.open(image_path) as img:
            # Convert to RGB (for RGBA cases)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Convert to bytes
            byte_arr = io.BytesIO()
            img.save(byte_arr, format='PNG')
            return byte_arr.getvalue()
    
    def create_parquet_dataset(self):
        """Create Parquet dataset using input/edited folder structure"""
        if not self.load_chart_files():
            return None
        
        print(f"\nCreating Parquet dataset...")
        print(f"Input: n-th chart without box")
        print(f"Edited: n+3-th chart with box (showing changes compared to input)")
        
        # Match by prefix index (e.g., 000000_BTCUSDT_...)
        input_dict = {}
        edited_dict = {}
        
        # Organize files by index
        for input_file in self.input_files:
            filename = input_file.name
            if filename[:6].isdigit():
                index = int(filename[:6])
                input_dict[index] = input_file
        
        for edited_file in self.edited_files:
            filename = edited_file.name
            if filename[:6].isdigit():
                index = int(filename[:6])
                edited_dict[index] = edited_file
        
        for index in tqdm(sorted(input_dict.keys())):
            if index not in edited_dict:
                continue
                
            input_file = input_dict[index]
            edited_file = edited_dict[index]
            
            input_info = self.parse_filename(input_file.name[7:]) 
            edited_info = self.parse_filename(edited_file.name[7:]) 
            
            if not input_info or not edited_info:
                continue
            
            input_image_bytes = self.image_to_bytes(input_file)
            edited_image_bytes = self.image_to_bytes(edited_file)
            
            edit_prompt = f"Predict next candle. RSI is {input_info['rsi']:.2f}, MACD is {input_info['macd']:.2f}"
            
            record = {
                'input_image': input_image_bytes,
                'edit_prompt': edit_prompt,
                'edited_image': edited_image_bytes,
                'input_filename': input_file.name,
                'edited_filename': edited_file.name,
                'input_rsi': input_info['rsi'],
                'input_macd': input_info['macd'],
                'output_rsi': edited_info['rsi'],
                'output_macd': edited_info['macd'],
                'symbol': input_info['symbol']
            }
            
            self.data_records.append(record)
        
        if not self.data_records:
            print("Error: No matched chart pairs found.")
            return None
        
        df = pd.DataFrame(self.data_records)
        
        schema = pa.schema([
            ('input_image', pa.binary()),
            ('edit_prompt', pa.string()),
            ('edited_image', pa.binary()),
            ('input_filename', pa.string()),
            ('edited_filename', pa.string()),
            ('input_rsi', pa.float64()),
            ('input_macd', pa.float64()),
            ('output_rsi', pa.float64()),
            ('output_macd', pa.float64()),
            ('symbol', pa.string())
        ])
        
        table = pa.Table.from_pandas(df, schema=schema)
        
        pq.write_table(table, self.output_file, compression='snappy')
        
        print(f"\nParquet file successfully created!")
        print(f"Filename: {self.output_file}")
        print(f"Total records: {len(df)}")
        print(f"File size: {os.path.getsize(self.output_file) / (1024*1024):.2f} MB")
        print(f"\nMatching info:")
        print(f"  - Input: n-th chart (no box)")
        print(f"  - Edited: n+3-th chart (box shows differences)")
        
        return df
    
    def verify_parquet(self, sample_count=3):
        """Verify the generated Parquet file"""
        print(f"\nVerifying Parquet file...")
        
        # Read parquet
        df = pd.read_parquet(self.output_file)
        
        print(f"Total records: {len(df)}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Print sample data
        print(f"\nSample data ({sample_count} records):")
        for i in range(min(sample_count, len(df))):
            print(f"\n[Record {i+1}]")
            print(f"  Edit Prompt: {df.iloc[i]['edit_prompt']}")
            print(f"  Input file: {df.iloc[i]['input_filename']}")
            print(f"  Output file: {df.iloc[i]['edited_filename']}")
            print(f"  Input image size: {len(df.iloc[i]['input_image'])} bytes")
            print(f"  Output image size: {len(df.iloc[i]['edited_image'])} bytes")
        
        # Test image reconstruction
        print(f"\nTesting image reconstruction...")
        sample_image = df.iloc[0]['input_image']
        img = Image.open(io.BytesIO(sample_image))
        print(f"  Image size: {img.size}")
        print(f"  Image mode: {img.mode}")
        
        return df
    
    def export_sample_images(self, num_samples=5, output_dir='parquet_samples'):
        """Export sample images from Parquet for inspection"""
        print(f"\nExporting sample images...")
        
        df = pd.read_parquet(self.output_file)
        os.makedirs(output_dir, exist_ok=True)
        
        for i in range(min(num_samples, len(df))):
            # Save input image
            input_img = Image.open(io.BytesIO(df.iloc[i]['input_image']))
            input_path = os.path.join(output_dir, f'sample_{i}_input.png')
            input_img.save(input_path)
            
            # Save edited image
            edited_img = Image.open(io.BytesIO(df.iloc[i]['edited_image']))
            edited_path = os.path.join(output_dir, f'sample_{i}_edited.png')
            edited_img.save(edited_path)
            
            # Save prompt text
            prompt_path = os.path.join(output_dir, f'sample_{i}_prompt.txt')
            with open(prompt_path, 'w') as f:
                f.write(df.iloc[i]['edit_prompt'])
            
            print(f"  Sample {i+1} saved")
        
        print(f"{num_samples} samples saved to: {output_dir}/")


# Usage example
if __name__ == "__main__":
    # Initialize converter
    converter = ChartToParquet(
        charts_dir='charts_btc',  # folder containing input/ and edited/ subfolders
        output_file='btc_chart_dataset.parquet'
    )
    
    # Create Parquet dataset
    df = converter.create_parquet_dataset()
    
    if df is not None:
        # Verify the generated file
        converter.verify_parquet(sample_count=3)
        
        # Export sample images (optional)
        converter.export_sample_images(num_samples=5)
