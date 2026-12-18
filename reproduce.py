"""Build the paper figures from the checked-in measurements on CPU."""
import os
from pathlib import Path

# Use a headless renderer and a fixed creation date for reproducible PDF metadata.
os.environ["MPLBACKEND"] = "Agg"
os.environ["SOURCE_DATE_EPOCH"] = "0"

from plotting import plot_comparison, plot_mass_fit_kl, plot_rankings_examples, plot_top1_shared
from scripts.analysis import summarize_colon_rq1
from scripts.analysis.archive import check_inputs


def main():
    check_inputs()
    print("Verified archived inputs. Rendering post-ablation paths…")
    plot_top1_shared.main()
    summarize_colon_rq1.main()
    print("Comparing matched-width ablations…")
    plot_comparison.main()
    plot_mass_fit_kl.figure(Path("figs/colon/mass_fit_kl"))
    plot_rankings_examples.figure(Path("figs/colon/token_examples"), plot_rankings_examples.collect_rows(None))
    print("Done. See paperfigs/top1path/ and figs/ for PNGs, vector PDFs and tables.")


if __name__ == "__main__":
    main()
