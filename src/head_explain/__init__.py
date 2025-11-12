"""Automated interpretability for transformer attention heads."""

__version__ = "0.1.0"

# Only import what's needed for analysis by default
# Heavy dependencies are lazy-loaded when needed

__all__ = [
    "HeadExplainer",
    "HeadSimulator",
    "ExplanationClusterer",
    "ReportGenerator",
    "ResultsAnalyzer",
]

def __getattr__(name):
    """Lazy import to avoid loading heavy dependencies unless needed."""
    if name == "HeadExplainer":
        from head_explain.head_explainer import HeadExplainer
        return HeadExplainer
    elif name == "HeadSimulator":
        from head_explain.head_simulate import HeadSimulator
        return HeadSimulator
    elif name == "ExplanationClusterer":
        from head_explain.cluster_labels import ExplanationClusterer
        return ExplanationClusterer
    elif name == "ReportGenerator":
        from head_explain.report import ReportGenerator
        return ReportGenerator
    elif name == "ResultsAnalyzer":
        from head_explain.analyze_results import ResultsAnalyzer
        return ResultsAnalyzer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
