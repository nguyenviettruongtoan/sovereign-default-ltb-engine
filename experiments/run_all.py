"""Orchestrator running all reproducible sovereign default experiments end-to-end."""

from __future__ import annotations

import time
from experiments import (
    exp_equilibrium_and_cpp,
    exp_fiscal_and_stress,
    exp_neural_surrogate,
    exp_smm_recovery,
    render_artifacts,
)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Running sovereign-default-ltb-engine full experiment suite ===")
    exp_equilibrium_and_cpp.run()
    exp_fiscal_and_stress.run()
    exp_smm_recovery.run()
    exp_neural_surrogate.run()
    render_artifacts.run()
    print(f"=== All experiments & artifacts completed in {time.perf_counter() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
