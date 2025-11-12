"""
CLI for analyzing and visualizing attention head explanation results.

Usage:
    python -m head_explain.analyze --help
    python -m head_explain.analyze --reports-dir reports
    python -m head_explain.analyze --experiments gpt-4o-mini --format both
"""

import argparse
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from .analyze_results import ResultsAnalyzer


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze and visualize attention head explanation results",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--reports-dir",
        type=str,
        default="reports",
        help="Directory containing experiment reports"
    )
    parser.add_argument(
        "--experiments",
        type=str,
        default=None,
        help="Comma-separated list of experiments to analyze (default: all)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for analysis results (default: same as reports-dir)"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["html", "png", "both"],
        default="both",
        help="Output format for reports"
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots (only create HTML report)"
    )
    
    return parser.parse_args()


def main():
    """Main analysis execution."""
    args = parse_args()
    
    print("=" * 80)
    print("Attention Head Analysis - Results Visualization")
    print("=" * 80)
    
    # Initialize analyzer
    print(f"\nLoading experiments from: {args.reports_dir}")
    analyzer = ResultsAnalyzer(reports_dir=args.reports_dir)
    
    # List available experiments
    experiments = analyzer.list_experiments()
    if not experiments:
        print(f"No experiments found in {args.reports_dir}")
        sys.exit(1)
    
    print(f"Found {len(experiments)} experiment(s):")
    for exp in experiments:
        print(f"  - {exp}")
    
    # Parse experiment selection
    if args.experiments:
        selected_experiments = [e.strip() for e in args.experiments.split(',')]
        # Validate experiments
        for exp in selected_experiments:
            if exp not in experiments:
                print(f"Error: Experiment '{exp}' not found")
                sys.exit(1)
        experiments = selected_experiments
    
    # Set output directory
    output_dir = Path(args.output) if args.output else Path(args.reports_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Generate comparison statistics
    print("\n" + "=" * 80)
    print("Experiment Comparison")
    print("=" * 80)
    comparison = analyzer.compare_experiments(experiments)
    print(comparison.to_string(index=False))
    
    # Generate plots
    if not args.no_plots and args.format in ["png", "both"]:
        print("\n" + "=" * 80)
        print("Generating Visualizations")
        print("=" * 80)
        
        # Generate plots for each experiment
        for exp in experiments:
            print(f"\nProcessing {exp}...")
            exp_output_dir = Path(args.reports_dir) / exp
            exp_output_dir.mkdir(exist_ok=True, parents=True)
            
            try:
                # Cluster distribution
                print("  - Cluster analysis...")
                fig = analyzer.plot_cluster_distribution(exp)
                fig.savefig(exp_output_dir / 'cluster_analysis.png', 
                           dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                # Heatmaps
                print("  - Simulation score heatmap...")
                fig = analyzer.plot_layer_head_heatmap(exp, 'sim_score')
                fig.savefig(exp_output_dir / 'heatmap_scores.png', 
                           dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                print("  - Cluster assignment heatmap...")
                fig = analyzer.plot_layer_head_heatmap(exp, 'cluster_id')
                fig.savefig(exp_output_dir / 'heatmap_clusters.png', 
                           dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                # Top heads
                print("  - Top heads...")
                fig = analyzer.plot_top_heads(exp, n=20)
                fig.savefig(exp_output_dir / 'top_heads.png', 
                           dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                print(f"  ✓ Plots saved to {exp_output_dir}")
                
            except Exception as e:
                print(f"  ✗ Error generating plots: {e}")
        
        # Generate comparison plots if multiple experiments
        if len(experiments) > 1:
            print(f"\nGenerating comparison plots...")
            
            try:
                print("  - Score distributions...")
                fig = analyzer.plot_score_distributions(experiments)
                fig.savefig(output_dir / 'score_comparison.png', 
                           dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                print("  - Experiment comparison summary...")
                fig = analyzer.plot_comparison_summary(experiments)
                fig.savefig(output_dir / 'experiment_comparison.png', 
                           dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                print(f"  ✓ Comparison plots saved to {output_dir}")
                
            except Exception as e:
                print(f"  ✗ Error generating comparison plots: {e}")
    
    # Generate HTML report
    if args.format in ["html", "both"]:
        print("\n" + "=" * 80)
        print("Generating HTML Report")
        print("=" * 80)
        
        report_path = output_dir / 'comparison_report.html'
        analyzer.export_comparison_report(str(report_path))
        print(f"✓ HTML report saved to {report_path}")
    
    print("\n" + "=" * 80)
    print("Analysis Complete!")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}")
    
    if not args.no_plots and args.format in ["png", "both"]:
        print("\nGenerated plots:")
        for exp in experiments:
            exp_dir = Path(args.reports_dir) / exp
            print(f"  {exp}:")
            for plot_file in ['cluster_analysis.png', 'heatmap_scores.png', 
                             'heatmap_clusters.png', 'top_heads.png']:
                plot_path = exp_dir / plot_file
                if plot_path.exists():
                    print(f"    - {plot_path}")
        
        if len(experiments) > 1:
            print(f"  Comparisons:")
            for plot_file in ['score_comparison.png', 'experiment_comparison.png']:
                plot_path = output_dir / plot_file
                if plot_path.exists():
                    print(f"    - {plot_path}")
    
    if args.format in ["html", "both"]:
        print(f"\nHTML Report: {output_dir / 'comparison_report.html'}")


if __name__ == "__main__":
    main()
