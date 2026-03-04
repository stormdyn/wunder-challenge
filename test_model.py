import numpy as np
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

    print("?? Loading scorer and model...")
    model = PredictionModel()
    scorer = ScorerStepByStep(train_path)

    print(f"? Features: {scorer.dim} | Rows: {len(scorer.dataset):,} | Sequences: {scorer.dataset['seq_ix'].nunique()}")
    print(f"? Prediction steps: {scorer.dataset['need_prediction'].sum():,}")

    print("\n?? Running evaluation (may take 10-60 sec)...")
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

    print(f"\n? Evaluation complete. Ready for submission!")