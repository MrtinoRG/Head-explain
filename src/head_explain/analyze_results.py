"""
Analyze and visualize results from head explanation experiments.

This module provides tools to compare different runs, visualize cluster distributions,
and analyze simulation scores across experiments.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


class ResultsAnalyzer:
    """Analyze and compare results from multiple experimental runs."""
    
    def __init__(self, reports_dir: str = "outputs"):
        """
        Initialize the analyzer.
        
        Args:
            reports_dir: Base directory containing report subdirectories
        """
        self.reports_dir = Path(reports_dir)
        self.experiments = {}
        self._load_experiments()
    
    def _load_experiments(self):
        """Load all available experiments from the reports directory."""
        if not self.reports_dir.exists():
            print(f"Reports directory {self.reports_dir} does not exist")
            return
        
        for exp_dir in self.reports_dir.iterdir():
            if exp_dir.is_dir():
                outputs_dir = exp_dir / "outputs"
                if outputs_dir.exists():
                    self.experiments[exp_dir.name] = self._load_experiment_data(outputs_dir)
    
    def _load_experiment_data(self, outputs_dir: Path) -> Dict:
        """Load data for a single experiment."""
        data = {}
        
        # Load summary CSV
        summary_path = outputs_dir / "summary.csv"
        if summary_path.exists():
            data['summary'] = pd.read_csv(summary_path)
        
        # Load explanations
        explanations_path = outputs_dir / "explanations.jsonl"
        if explanations_path.exists():
            explanations = []
            with open(explanations_path, 'r') as f:
                for line in f:
                    explanations.append(json.loads(line))
            data['explanations'] = pd.DataFrame(explanations)
        
        # Load clusters
        clusters_path = outputs_dir / "clusters.json"
        if clusters_path.exists():
            with open(clusters_path, 'r') as f:
                data['clusters'] = json.load(f)
        
        # Load scores parquet if available
        scores_path = outputs_dir / "scores.parquet"
        if scores_path.exists():
            data['scores'] = pd.read_parquet(scores_path)
        
        return data
    
    def list_experiments(self) -> List[str]:
        """List all available experiments."""
        return list(self.experiments.keys())
    
    def get_experiment_stats(self, experiment: str) -> Dict:
        """Get summary statistics for an experiment."""
        if experiment not in self.experiments:
            raise ValueError(f"Experiment {experiment} not found")
        
        exp_data = self.experiments[experiment]
        stats = {}
        
        if 'summary' in exp_data:
            df = exp_data['summary']
            stats['n_heads'] = len(df)
            stats['n_clusters'] = df['cluster_id'].nunique() - (1 if -1 in df['cluster_id'].values else 0)
            stats['n_unclustered'] = (df['cluster_id'] == -1).sum()
            stats['mean_sim_score'] = df['sim_score'].mean()
            stats['median_sim_score'] = df['sim_score'].median()
            stats['std_sim_score'] = df['sim_score'].std()
        
        if 'clusters' in exp_data:
            clusters = exp_data['clusters']['clusters']
            stats['cluster_sizes'] = [c['n_members'] for c in clusters]
            stats['mean_agreement'] = np.mean([c['agreement'] for c in clusters])
            stats['mean_specificity'] = np.mean([c['specificity'] for c in clusters])
        
        return stats
    
    def compare_experiments(self, experiments: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Compare multiple experiments side by side.
        
        Args:
            experiments: List of experiment names to compare. If None, compare all.
        
        Returns:
            DataFrame with comparison statistics
        """
        if experiments is None:
            experiments = self.list_experiments()
        
        comparison = []
        for exp in experiments:
            stats = self.get_experiment_stats(exp)
            stats['experiment'] = exp
            comparison.append(stats)
        
        return pd.DataFrame(comparison)
    
    def plot_score_distributions(self, experiments: Optional[List[str]] = None, 
                                 figsize: Tuple[int, int] = (12, 6)):
        """
        Plot simulation score distributions for multiple experiments.
        
        Args:
            experiments: List of experiment names. If None, plot all.
            figsize: Figure size
        """
        if experiments is None:
            experiments = self.list_experiments()
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Violin plot
        data_for_violin = []
        for exp in experiments:
            if 'summary' in self.experiments[exp]:
                df = self.experiments[exp]['summary']
                for score in df['sim_score']:
                    data_for_violin.append({'experiment': exp, 'sim_score': score})
        
        df_violin = pd.DataFrame(data_for_violin)
        sns.violinplot(data=df_violin, x='experiment', y='sim_score', ax=axes[0])
        axes[0].set_title('Simulation Score Distribution')
        axes[0].set_xlabel('Experiment')
        axes[0].set_ylabel('Simulation Score')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Box plot
        sns.boxplot(data=df_violin, x='experiment', y='sim_score', ax=axes[1])
        axes[1].set_title('Simulation Score Box Plot')
        axes[1].set_xlabel('Experiment')
        axes[1].set_ylabel('Simulation Score')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def plot_cluster_distribution(self, experiment: str, figsize: Tuple[int, int] = (14, 8)):
        """
        Plot cluster distribution for a single experiment.
        
        Args:
            experiment: Experiment name
            figsize: Figure size
        """
        if experiment not in self.experiments:
            raise ValueError(f"Experiment {experiment} not found")
        
        exp_data = self.experiments[experiment]
        if 'summary' not in exp_data or 'clusters' not in exp_data:
            raise ValueError(f"Required data not found for {experiment}")
        
        df = exp_data['summary']
        clusters = exp_data['clusters']['clusters']
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Cluster size distribution
        cluster_sizes = df[df['cluster_id'] != -1].groupby('cluster_id').size()
        axes[0, 0].bar(range(len(cluster_sizes)), cluster_sizes.values)
        axes[0, 0].set_title('Cluster Sizes')
        axes[0, 0].set_xlabel('Cluster ID')
        axes[0, 0].set_ylabel('Number of Heads')
        
        # Scores by cluster
        clustered_df = df[df['cluster_id'] != -1].copy()
        if len(clustered_df) > 0:
            sns.boxplot(data=clustered_df, x='cluster_id', y='sim_score', ax=axes[0, 1])
            axes[0, 1].set_title('Simulation Scores by Cluster')
            axes[0, 1].set_xlabel('Cluster ID')
            axes[0, 1].set_ylabel('Simulation Score')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Cluster agreement scores
        cluster_ids = [c['cluster_id'] for c in clusters]
        agreements = [c['agreement'] for c in clusters]
        axes[1, 0].bar(range(len(cluster_ids)), agreements)
        axes[1, 0].set_title('Cluster Agreement Scores')
        axes[1, 0].set_xlabel('Cluster Index')
        axes[1, 0].set_ylabel('Agreement')
        axes[1, 0].axhline(y=0.8, color='r', linestyle='--', label='0.8 threshold')
        axes[1, 0].legend()
        
        # Top clusters by size
        top_clusters = sorted(clusters, key=lambda x: x['n_members'], reverse=True)[:10]
        labels = [c['canonical_label'][:30] + '...' if len(c['canonical_label']) > 30 
                 else c['canonical_label'] for c in top_clusters]
        sizes = [c['n_members'] for c in top_clusters]
        
        axes[1, 1].barh(range(len(labels)), sizes)
        axes[1, 1].set_yticks(range(len(labels)))
        axes[1, 1].set_yticklabels(labels, fontsize=8)
        axes[1, 1].set_title('Top 10 Clusters by Size')
        axes[1, 1].set_xlabel('Number of Heads')
        axes[1, 1].invert_yaxis()
        
        plt.suptitle(f'Cluster Analysis: {experiment}', fontsize=14, y=1.00)
        plt.tight_layout()
        return fig
    
    def plot_layer_head_heatmap(self, experiment: str, metric: str = 'sim_score',
                               figsize: Tuple[int, int] = (12, 8)):
        """
        Plot a heatmap of scores across layers and heads.
        
        Args:
            experiment: Experiment name
            metric: Metric to plot ('sim_score' or 'cluster_id')
            figsize: Figure size
        """
        if experiment not in self.experiments:
            raise ValueError(f"Experiment {experiment} not found")
        
        df = self.experiments[experiment]['summary']
        
        # Create pivot table
        pivot = df.pivot(index='layer', columns='head', values=metric)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if metric == 'sim_score':
            sns.heatmap(pivot, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Simulation Score'})
            title = f'Simulation Scores Heatmap: {experiment}'
        else:
            sns.heatmap(pivot, annot=True, fmt='.0f', cmap='tab20', ax=ax, cbar_kws={'label': 'Cluster ID'})
            title = f'Cluster Assignment Heatmap: {experiment}'
        
        ax.set_title(title)
        ax.set_xlabel('Head')
        ax.set_ylabel('Layer')
        
        plt.tight_layout()
        return fig
    
    def plot_top_heads(self, experiment: str, n: int = 20, figsize: Tuple[int, int] = (12, 8)):
        """
        Plot the top N heads by simulation score.
        
        Args:
            experiment: Experiment name
            n: Number of top heads to display
            figsize: Figure size
        """
        if experiment not in self.experiments:
            raise ValueError(f"Experiment {experiment} not found")
        
        df = self.experiments[experiment]['summary']
        top_heads = df.nlargest(n, 'sim_score')
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create labels
        labels = [f"L{row['layer']}H{row['head']}" for _, row in top_heads.iterrows()]
        scores = top_heads['sim_score'].values
        colors = ['red' if row['cluster_id'] == -1 else 'blue' 
                 for _, row in top_heads.iterrows()]
        
        bars = ax.barh(range(len(labels)), scores, color=colors, alpha=0.7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel('Simulation Score')
        ax.set_title(f'Top {n} Attention Heads by Simulation Score: {experiment}')
        ax.invert_yaxis()
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='blue', alpha=0.7, label='Clustered'),
                          Patch(facecolor='red', alpha=0.7, label='Unclustered')]
        ax.legend(handles=legend_elements)
        
        plt.tight_layout()
        return fig
    
    def plot_comparison_summary(self, experiments: Optional[List[str]] = None,
                               figsize: Tuple[int, int] = (16, 10)):
        """
        Create a comprehensive comparison plot across experiments.
        
        Args:
            experiments: List of experiment names. If None, compare all.
            figsize: Figure size
        """
        if experiments is None:
            experiments = self.list_experiments()
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        stats_data = []
        for exp in experiments:
            stats = self.get_experiment_stats(exp)
            stats['experiment'] = exp
            stats_data.append(stats)
        
        df_stats = pd.DataFrame(stats_data)
        
        # Number of heads
        axes[0, 0].bar(df_stats['experiment'], df_stats['n_heads'])
        axes[0, 0].set_title('Number of Heads Analyzed')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Number of clusters
        axes[0, 1].bar(df_stats['experiment'], df_stats['n_clusters'])
        axes[0, 1].set_title('Number of Clusters Found')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Unclustered heads
        axes[0, 2].bar(df_stats['experiment'], df_stats['n_unclustered'], color='orange')
        axes[0, 2].set_title('Unclustered Heads')
        axes[0, 2].set_ylabel('Count')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # Mean simulation scores
        axes[1, 0].bar(df_stats['experiment'], df_stats['mean_sim_score'], color='green')
        axes[1, 0].set_title('Mean Simulation Score')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Mean agreement
        if 'mean_agreement' in df_stats.columns:
            axes[1, 1].bar(df_stats['experiment'], df_stats['mean_agreement'], color='purple')
            axes[1, 1].set_title('Mean Cluster Agreement')
            axes[1, 1].set_ylabel('Agreement')
            axes[1, 1].axhline(y=0.8, color='r', linestyle='--', alpha=0.5)
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Mean specificity
        if 'mean_specificity' in df_stats.columns:
            axes[1, 2].bar(df_stats['experiment'], df_stats['mean_specificity'], color='teal')
            axes[1, 2].set_title('Mean Cluster Specificity')
            axes[1, 2].set_ylabel('Specificity')
            axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.suptitle('Experiment Comparison Summary', fontsize=16, y=1.00)
        plt.tight_layout()
        return fig
    
    def export_comparison_report(self, output_path: str = "comparison_report.html"):
        """
        Generate an HTML report comparing all experiments.
        
        Args:
            output_path: Path to save the HTML report
        """
        experiments = self.list_experiments()
        comparison_df = self.compare_experiments(experiments)
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Experiment Comparison Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #333; }}
                h2 {{ color: #666; margin-top: 30px; }}
                table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #4CAF50; color: white; }}
                tr:nth-child(even) {{ background-color: #f2f2f2; }}
                .metric {{ font-weight: bold; color: #4CAF50; }}
            </style>
        </head>
        <body>
            <h1>Attention Head Analysis - Experiment Comparison</h1>
            <p>Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <h2>Overall Statistics</h2>
            {comparison_df.to_html(index=False)}
            
            <h2>Experiment Details</h2>
        """
        
        for exp in experiments:
            stats = self.get_experiment_stats(exp)
            html += f"""
            <h3>{exp}</h3>
            <ul>
                <li><span class="metric">Total Heads:</span> {stats.get('n_heads', 'N/A')}</li>
                <li><span class="metric">Clusters:</span> {stats.get('n_clusters', 'N/A')}</li>
                <li><span class="metric">Unclustered:</span> {stats.get('n_unclustered', 'N/A')}</li>
                <li><span class="metric">Mean Sim Score:</span> {stats.get('mean_sim_score', 'N/A'):.3f}</li>
                <li><span class="metric">Median Sim Score:</span> {stats.get('median_sim_score', 'N/A'):.3f}</li>
                <li><span class="metric">Std Sim Score:</span> {stats.get('std_sim_score', 'N/A'):.3f}</li>
            </ul>
            """
            
            if 'summary' in self.experiments[exp]:
                top_5 = self.experiments[exp]['summary'].nlargest(5, 'sim_score')
                html += f"""
                <h4>Top 5 Heads</h4>
                {top_5[['layer', 'head', 'explanation', 'sim_score', 'cluster_label']].to_html(index=False)}
                """
        
        html += """
        </body>
        </html>
        """
        
        with open(output_path, 'w') as f:
            f.write(html)
        
        print(f"Report saved to {output_path}")


def main():
    """Example usage of the ResultsAnalyzer."""
    analyzer = ResultsAnalyzer()
    
    print("Available experiments:")
    for exp in analyzer.list_experiments():
        print(f"  - {exp}")
    
    if not analyzer.list_experiments():
        print("No experiments found in reports directory")
        return
    
    # Generate comparison
    print("\nGenerating comparison...")
    comparison = analyzer.compare_experiments()
    print("\n", comparison)
    
    # Generate plots for each experiment
    for exp in analyzer.list_experiments():
        print(f"\nGenerating plots for {exp}...")
        
        try:
            fig = analyzer.plot_cluster_distribution(exp)
            fig.savefig(f'reports/{exp}/cluster_analysis.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            fig = analyzer.plot_layer_head_heatmap(exp, 'sim_score')
            fig.savefig(f'reports/{exp}/heatmap_scores.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            fig = analyzer.plot_top_heads(exp)
            fig.savefig(f'reports/{exp}/top_heads.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            print(f"  Plots saved to reports/{exp}/")
        except Exception as e:
            print(f"  Error generating plots: {e}")
    
    # Generate comparison plots
    if len(analyzer.list_experiments()) > 1:
        print("\nGenerating comparison plots...")
        fig = analyzer.plot_score_distributions()
        fig.savefig('reports/score_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        fig = analyzer.plot_comparison_summary()
        fig.savefig('reports/experiment_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        print("  Comparison plots saved to reports/")
    
    # Generate HTML report
    print("\nGenerating HTML report...")
    analyzer.export_comparison_report('reports/comparison_report.html')


if __name__ == "__main__":
    main()
