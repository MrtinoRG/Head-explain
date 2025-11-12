"""
Command-line interface for attention head interpretability pipeline.

This module orchestrates the complete pipeline: data loading, instrumentation,
event selection, explanation generation, simulation, clustering, and reporting.

Usage:
    python -m src.cli --model gpt2 --sources wikitext --windows 1500 --outdir outputs/

References:
- Adapted from OpenAI's automated-interpretability pipeline
  https://github.com/openai/automated-interpretability
"""

import argparse
import logging
from pathlib import Path
import sys

from .data_sources import get_data_sources, sample_windows
from .tl_instrument import HeadInstrumentor
from .head_event_select import select_events, deduplicate_events
from .head_explainer import HeadExplainer
from .head_simulate import HeadSimulator
from .cluster_labels import ExplanationClusterer
from .report import ReportGenerator

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
        ]
    )


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Automated interpretability for attention heads",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Run command (default pipeline)
    run_parser = subparsers.add_parser('run', help='Run the full interpretability pipeline')
    
    # Model args
    parser.add_argument(
        "--model",
        type=str,
        default="gpt2",
        help="Model name (gpt2, gpt2-medium, etc.)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu)"
    )
    
    # Data args
    parser.add_argument(
        "--sources",
        type=str,
        default="wikitext",
        help="Comma-separated data sources (wikitext,stackexchange)"
    )
    parser.add_argument(
        "--stackexchange-dir",
        type=str,
        default=None,
        help="Directory containing StackExchange data (required if using stackexchange)"
    )
    parser.add_argument(
        "--windows",
        type=int,
        default=1500,
        help="Number of text windows to sample"
    )
    parser.add_argument(
        "--window-len",
        type=int,
        default=192,
        help="Length of each text window in tokens"
    )
    
    # Event selection args
    parser.add_argument(
        "--topk",
        type=int,
        default=200,
        help="Number of top events to keep per head"
    )
    parser.add_argument(
        "--max-heads",
        type=int,
        default=200,
        help="Maximum number of heads to analyze"
    )
    
    # OpenAI args
    parser.add_argument(
        "--openai-model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model for explanation generation"
    )
    
    # Clustering args
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence transformer model for embeddings"
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=3,
        help="Minimum cluster size for HDBSCAN (default: 3, more lenient than 5)"
    )
    
    # Output args
    parser.add_argument(
        "--outdir",
        type=str,
        default="outputs",
        help="Output directory for results"
    )
    
    # Pipeline control
    parser.add_argument(
        "--skip-cache",
        action="store_true",
        help="Skip activation caching (use existing cache)"
    )
    parser.add_argument(
        "--skip-explain",
        action="store_true",
        help="Skip explanation generation (use existing explanations)"
    )
    parser.add_argument(
        "--skip-simulate",
        action="store_true",
        help="Skip simulation (use existing scores)"
    )
    parser.add_argument(
        "--skip-cluster",
        action="store_true",
        help="Skip clustering (use existing clusters)"
    )
    
    # Other
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    return parser.parse_args()


def main():
    """Main pipeline execution."""
    args = parse_args()
    setup_logging(args.verbose)
    
    logger.info("=" * 80)
    logger.info("Automated Interpretability for Attention Heads")
    logger.info("=" * 80)
    logger.info(f"Model: {args.model}")
    logger.info(f"Output directory: {args.outdir}")
    
    # Create output directory
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Parse data sources
    source_list = [s.strip() for s in args.sources.split(',')]
    include_wikitext = 'wikitext' in source_list
    include_stackexchange = 'stackexchange' in source_list
    
    # Sample data
    logger.info("\n" + "=" * 80)
    logger.info("Sampling text data")
    logger.info("=" * 80)
    
    sources = get_data_sources(
        include_wikitext=include_wikitext,
        include_stackexchange=include_stackexchange,
        stackexchange_dir=args.stackexchange_dir,
        max_examples_per_source=5000
    )
    
    if not sources:
        logger.error("No data sources available!")
        sys.exit(1)
    
    windows = sample_windows(
        sources,
        window_len=args.window_len,
        max_windows=args.windows
    )
    
    logger.info(f"Sampled {len(windows)} text windows")
    
    # Instrument model and cache activations
    cache_path = outdir / "raw_events.parquet"
    
    if not args.skip_cache or not cache_path.exists():
        logger.info("\n" + "=" * 80)
        logger.info("Instrumenting model and caching activations")
        logger.info("=" * 80)
        
        instrumentor = HeadInstrumentor(
            model_name=args.model,
            device=args.device
        )
        
        cache_df = instrumentor.run_and_cache(
            windows,
            max_length=args.window_len
        )
        
        instrumentor.save_cache(cache_df, str(cache_path))
    else:
        logger.info(f"Using existing cache: {cache_path}")
        from .tl_instrument import load_cache
        cache_df = load_cache(str(cache_path))
        
        # Still need instrumentor for tokenizer
        instrumentor = HeadInstrumentor(
            model_name=args.model,
            device=args.device
        )
    
    # Select salient events
    logger.info("\n" + "=" * 80)
    logger.info("Selecting salient events")
    logger.info("=" * 80)
    
    events_by_head = select_events(
        cache_df,
        tokenizer_fn=instrumentor.get_token_str,
        topk=args.topk
    )
    
    logger.info(f"Selected events for {len(events_by_head)} heads")
    
    # Generate explanations
    explanations_path = outdir / "explanations.jsonl"
    
    if not args.skip_explain or not explanations_path.exists():
        logger.info("\n" + "=" * 80)
        logger.info("Generating explanations")
        logger.info("=" * 80)
        
        explainer = HeadExplainer(
            model_name=args.openai_model
        )
        
        explanations = explainer.generate_explanations_batch(
            events_by_head,
            model_name=args.model,
            max_heads=args.max_heads
        )
        
        explainer.save_explanations(explanations, str(explanations_path))
    else:
        logger.info(f"Using existing explanations: {explanations_path}")
        from .head_explainer import load_explanations
        explanations_dicts = load_explanations(str(explanations_path))
        
        # Convert back to HeadExplanation objects (simplified)
        from .head_explainer import HeadExplanation
        explanations = []
        for exp_dict in explanations_dicts:
            explanations.append(HeadExplanation(
                layer=exp_dict['layer'],
                head=exp_dict['head'],
                explanation=exp_dict['explanation'],
                positives=exp_dict.get('positives', []),
                negatives=exp_dict.get('negatives', []),
                examples=[],
                stats=exp_dict.get('stats', {})
            ))
    
    # Simulate and score
    scores_path = outdir / "scores.parquet"
    
    if not args.skip_simulate or not scores_path.exists():
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: Simulating and scoring explanations")
        logger.info("=" * 80)
        
        simulator = HeadSimulator(instrumentor)
        
        scores = simulator.simulate_batch(explanations)
        
        simulator.save_scores(scores, str(scores_path))
    else:
        logger.info(f"Using existing scores: {scores_path}")
    
    # Cluster explanations
    clusters_path = outdir / "clusters.json"
    
    if not args.skip_cluster or not clusters_path.exists():
        logger.info("\n" + "=" * 80)
        logger.info("STEP 6: Clustering explanations")
        logger.info("=" * 80)
        
        # Load explanations as dicts if we skipped generation
        if args.skip_explain:
            from .head_explainer import load_explanations
            explanations_dicts = load_explanations(str(explanations_path))
        else:
            explanations_dicts = [exp.to_dict() for exp in explanations]
        
        clusterer = ExplanationClusterer(
            embedding_model=args.embedding_model,
            min_cluster_size=args.min_cluster_size,
            openai_model=args.openai_model,
            device=args.device
        )
        
        clusters = clusterer.cluster_explanations(explanations_dicts)
        
        clusterer.save_clusters(clusters, str(clusters_path))
    else:
        logger.info(f"Using existing clusters: {clusters_path}")
    
    # Generate report
    logger.info("\n" + "=" * 80)
    logger.info("STEP 7: Generating report")
    logger.info("=" * 80)
    
    report_path = outdir / "report.md"
    summary_path = outdir / "summary.csv"
    
    reporter = ReportGenerator()
    
    # Generate Markdown report
    report = reporter.generate_report(
        explanations_path=str(explanations_path),
        scores_path=str(scores_path),
        clusters_path=str(clusters_path),
        model_name=args.model,
        data_sources=args.sources,
        n_windows=args.windows,
        topk=args.topk,
        openai_model=args.openai_model,
        output_path=str(report_path)
    )
    
    # Generate CSV summary
    reporter.generate_summary_csv(
        explanations_path=str(explanations_path),
        scores_path=str(scores_path),
        clusters_path=str(clusters_path),
        output_path=str(summary_path)
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Results saved to: {outdir}")
    logger.info(f"  - Activations cache: {cache_path}")
    logger.info(f"  - Explanations: {explanations_path}")
    logger.info(f"  - Scores: {scores_path}")
    logger.info(f"  - Clusters: {clusters_path}")
    logger.info(f"  - Report: {report_path}")
    logger.info(f"  - Summary: {summary_path}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
