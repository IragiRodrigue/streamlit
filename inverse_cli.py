# inverse_cli.py

import argparse
import time
import pandas as pd

from db import load_active_pipeline, get_all_experiments
from ml.inverse_design import InverseDesignEngine, DesignConstraints


def main():
    parser = argparse.ArgumentParser(description="Inverse Design CLI")

    parser.add_argument("--target", type=float, required=True, help="Target diameter (µm)")
    parser.add_argument("--polymer", type=str, default="PCL")
    parser.add_argument("--solvent", type=str, default="CHF")
    parser.add_argument("--method", type=str, default="differential_evolution")
    parser.add_argument("--n", type=int, default=5, help="Number of solutions")

    args = parser.parse_args()

    # Load model
    pipeline, features, _ = load_active_pipeline()
    if pipeline is None:
        print("❌ No trained model found.")
        return

    # Load data
    df_exp = get_all_experiments()

    # Constraints
    c = DesignConstraints()
    
    engine = InverseDesignEngine(pipeline, features)
    engine.constraints = c

    print("\n🚀 Running Inverse Design...")
    t0 = time.time()

    results = engine.run_full_search(
        target_um=args.target,
        polymers=[args.polymer],
        solvents=[args.solvent],
        method=args.method,
        n_top_total=args.n,
        df_experiments=df_exp,
    )

    elapsed = time.time() - t0

    if not results:
        print("❌ No solution found.")
        return

    print(f"\n✅ {len(results)} solutions found in {elapsed:.2f}s\n")

    # Display results
    for r in results:
        print(f"--- Solution #{r.rank} ---")
        print(f"Polymer/Solvent : {r.polymer_1} / {r.solvent_1}")
        print(f"Voltage         : {r.voltage_kv:.2f} kV")
        print(f"Flow            : {r.flow_ml_hr:.3f} mL/h")
        print(f"Distance        : {r.distance_cm:.2f} cm")
        print(f"Ratio           : {r.polymer_ratio_ww:.2f} %")
        print(f"Predicted Ø     : {r.predicted_diameter:.4f} µm")
        print(f"Error           : {r.error_um:.4f} µm ({r.error_pct:.2f}%)\n")

    # Save CSV
    df_res = pd.DataFrame([r.to_dict() for r in results])
    filename = f"inverse_{args.target:.3f}.csv"
    df_res.to_csv(filename, index=False)
    print(f"📁 Results saved to {filename}")


if __name__ == "__main__":
    main()