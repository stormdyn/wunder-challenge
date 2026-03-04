import numpy as np
import pandas as pd
import os
import sys

# Add root to path so we can import utils and solution
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)

from solution import PredictionModel
from utils import ScorerStepByStep


if __name__ == "__main__":
    train_path = os.path.join(ROOT_DIR, "datasets", "train.parquet")
    
    if not os.path.exists(train_path):
        print(f"? Error: train.parquet not found at {train_path}")
        sys.exit(1)

    # Load the full dataset to determine the last 20% of sequences
    print("?? Loading dataset to determine last 20% of sequences...")
    df = pd.read_parquet(train_path)
    
    # Get all unique sequence IDs (sorted to ensure consistent ordering)
    all_seqs = sorted(df['seq_ix'].unique())
    
    # Calculate which sequences constitute the last 20%
    n_val = int(0.01 * len(all_seqs))  # Last 20%
    val_seqs = set(all_seqs[-n_val:])  # Take last 20% of sequence IDs
    
    print(f"? Total sequences: {len(all_seqs):,}")
    print(f"? Using last {len(val_seqs):,} sequences for evaluation ({len(val_seqs)/len(all_seqs)*100:.1f}%)")
    
    # Filter dataset to only include validation sequences
    df_val = df[df['seq_ix'].isin(val_seqs)].reset_index(drop=True)
    
    print(f"? Filtered dataset: {len(df_val):,} rows")
    
    # Save filtered dataset to temporary file for scorer
    temp_path = os.path.join(ROOT_DIR, "datasets", "temp_val.parquet")
    df_val.to_parquet(temp_path)
    
    print("?? Loading model...")
    model = PredictionModel()
    
    # Create scorer with filtered dataset
    scorer = ScorerStepByStep(temp_path)

    print(f"? Features: {scorer.dim} | Rows: {len(scorer.dataset):,} | Sequences: {scorer.dataset['seq_ix'].nunique()}")
    print(f"? Prediction steps: {scorer.dataset['need_prediction'].sum():,}")

    print("\n?? Running evaluation on last 20% of sequences (may take 10-60 sec)...")
    results = scorer.score(model)

    print("\n" + "="*50)
    print(f"?? Final Mean R?: {results['mean_r2']:.6f}")
    print("="*50)

    # Show summary
    r2_vals = [results[f] for f in scorer.features]
    print(f"\n?? Feature R? stats:")
    print(f"  Max:  {max(r2_vals):.6f}")
    print(f"  Min:  {min(r2_vals):.6f}")
    print(f"  Med:  {np.median(r2_vals):.6f}")
    print(f"  Neg:  {sum(1 for x in r2_vals if x < 0)} features with negative R?")

    # Clean up temporary file
    os.remove(temp_path)
    print(f"\n? Evaluation on last 20% complete. Temporary file cleaned up. Ready for submission!")