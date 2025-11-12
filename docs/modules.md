# API Reference

This page provides detailed documentation for the core modules in `head-explain`.

## Core Modules

### data_sources

Data loading and sampling utilities.

**Functions:**

- `get_data_sources(include_wikitext=True, include_stackexchange=False, stackexchange_dir=None, max_examples_per_source=10000)`
  - Load text data from WikiText and/or StackExchange
  - Returns list of text examples

- `sample_windows(sources, window_len=192, max_windows=1500)`
  - Sample diverse text windows from sources
  - Returns list of text windows

**Usage:**

```python
from head_explain.data_sources import get_data_sources, sample_windows

sources = get_data_sources(include_wikitext=True)
windows = sample_windows(sources, window_len=192, max_windows=1500)
```

### tl_instrument

TransformerLens instrumentation for capturing attention head activations.

**Class: HeadInstrumentor**

Methods:

- `__init__(model_name='gpt2', device='cuda')`
  - Initialize with model name and device

- `run_and_cache(text_windows, max_length=192)`
  - Run model on text windows and cache activations
  - Returns pandas DataFrame with cached activations

- `get_token_str(token_id)`
  - Convert token ID to string representation

**Usage:**

```python
from head_explain.tl_instrument import HeadInstrumentor

instrumentor = HeadInstrumentor(model_name='gpt2', device='cuda')
cache_df = instrumentor.run_and_cache(windows, max_length=192)
```

### head_event_select

Select salient events from cached activations.

**Functions:**

- `select_events(cache_df, tokenizer_fn, topk=200)`
  - Select top-K salient events per head based on activation norms
  - Returns dict mapping head IDs to event lists

- `deduplicate_events(events_by_head, max_per_head=200)`
  - Remove duplicate events while preserving diversity
  - Returns deduplicated events dict

**Usage:**

```python
from head_explain.head_event_select import select_events

events = select_events(cache_df, instrumentor.get_token_str, topk=200)
```

### head_explainer

Generate natural language explanations using OpenAI API.

**Class: HeadExplainer**

Methods:

- `__init__(model_name='gpt-4o-mini', api_key=None)`
  - Initialize with OpenAI model name
  - API key read from environment if not provided

- `generate_explanations_batch(events_by_head, model_name='gpt2', max_heads=200)`
  - Generate explanations for multiple heads
  - Returns list of explanation dictionaries

- `save_explanations(explanations, output_path)`
  - Save explanations to JSONL file

- `load_explanations(input_path)`
  - Load explanations from JSONL file

**Usage:**

```python
from head_explain.head_explainer import HeadExplainer

explainer = HeadExplainer(model_name='gpt-4o-mini')
explanations = explainer.generate_explanations_batch(
    events_by_head,
    model_name='gpt2',
    max_heads=200
)
```

### head_simulate

Simulate and score explanations.

**Class: HeadSimulator**

Methods:

- `__init__(instrumentor)`
  - Initialize with HeadInstrumentor instance

- `simulate_batch(explanations)`
  - Run simulations for all explanations
  - Returns pandas DataFrame with scores

- `simulate_one(explanation)`
  - Simulate a single explanation
  - Returns simulation score

**Usage:**

```python
from head_explain.head_simulate import HeadSimulator

simulator = HeadSimulator(instrumentor)
scores_df = simulator.simulate_batch(explanations)
```

### cluster_labels

Cluster similar explanations and generate canonical labels.

**Class: ExplanationClusterer**

Methods:

- `__init__(embedding_model='all-MiniLM-L6-v2', min_cluster_size=5)`
  - Initialize with sentence transformer model

- `cluster_explanations(explanations, scores_df)`
  - Cluster explanations using HDBSCAN
  - Returns clustering results dictionary

- `generate_canonical_labels(clusters, openai_model='gpt-4o-mini')`
  - Generate canonical labels for clusters using OpenAI
  - Returns dict mapping cluster IDs to labels

**Usage:**

```python
from head_explain.cluster_labels import ExplanationClusterer

clusterer = ExplanationClusterer(min_cluster_size=5)
clusters = clusterer.cluster_explanations(explanations, scores_df)
labels = clusterer.generate_canonical_labels(clusters)
```

### report

Generate comprehensive analysis reports.

**Class: ReportGenerator**

Methods:

- `__init__(output_dir='outputs')`
  - Initialize with output directory

- `generate_report(explanations, scores_df, clusters, model_name='gpt2')`
  - Generate comprehensive Markdown report
  - Saves to output directory

- `generate_summary_csv(explanations, scores_df, clusters)`
  - Generate CSV summary of all results
  - Saves to output directory

**Usage:**

```python
from head_explain.report import ReportGenerator

reporter = ReportGenerator(output_dir='outputs')
reporter.generate_report(explanations, scores_df, clusters, model_name='gpt2')
reporter.generate_summary_csv(explanations, scores_df, clusters)
```

### cli

Command-line interface for running the full pipeline.

**Function: main()**

Orchestrates the complete pipeline:

1. Parse command-line arguments
2. Load and sample data
3. Instrument model and cache activations
4. Select salient events
5. Generate explanations
6. Simulate and score
7. Cluster explanations
8. Generate reports

**Usage:**

```bash
head-explain --model gpt2 --sources wikitext --outdir outputs/
```

Or import in Python:

```python
from head_explain.cli import main
import sys

# Set command-line arguments
sys.argv = [
    'head-explain',
    '--model', 'gpt2',
    '--sources', 'wikitext',
    '--outdir', 'outputs/'
]

main()
```

## Data Structures

### Explanation Dictionary

Each explanation is a dictionary with:

```python
{
    'head_id': str,           # e.g., 'L5H3' for layer 5, head 3
    'layer': int,
    'head': int,
    'explanation': str,       # Natural language explanation
    'positive_examples': list, # Test cases that should activate
    'negative_examples': list, # Test cases that should not activate
    'raw_events': list        # Original salient events
}
```

### Events Dictionary

Events are organized by head:

```python
{
    'L5H3': [
        {
            'position': int,
            'token': str,
            'context_before': str,
            'context_after': str,
            'activation_norm': float,
            'attention_pattern': dict
        },
        # ... more events
    ],
    # ... more heads
}
```

### Scores DataFrame

Simulation scores in pandas DataFrame:

| head_id | sim_score | pos_mean | neg_mean | pos_std | neg_std |
|---------|-----------|----------|----------|---------|---------|
| L5H3    | 0.85      | 2.34     | 1.12     | 0.45    | 0.38    |

### Clusters Dictionary

Clustering results:

```python
{
    'cluster_assignments': list,  # Cluster ID per explanation
    'cluster_sizes': dict,         # Size of each cluster
    'canonical_labels': dict,      # Generated labels
    'noise_count': int            # Number of unclustered items
}
```

## Examples

### Full Pipeline Example

```python
from head_explain import (
    get_data_sources,
    sample_windows,
    HeadInstrumentor,
    select_events,
    HeadExplainer,
    HeadSimulator,
    ExplanationClusterer,
    ReportGenerator
)

# 1. Load data
sources = get_data_sources(include_wikitext=True)
windows = sample_windows(sources, window_len=192, max_windows=1500)

# 2. Instrument and cache
instrumentor = HeadInstrumentor(model_name='gpt2', device='cuda')
cache_df = instrumentor.run_and_cache(windows, max_length=192)

# 3. Select events
events = select_events(cache_df, instrumentor.get_token_str, topk=200)

# 4. Generate explanations
explainer = HeadExplainer(model_name='gpt-4o-mini')
explanations = explainer.generate_explanations_batch(events, max_heads=200)

# 5. Simulate and score
simulator = HeadSimulator(instrumentor)
scores_df = simulator.simulate_batch(explanations)

# 6. Cluster
clusterer = ExplanationClusterer(min_cluster_size=5)
clusters = clusterer.cluster_explanations(explanations, scores_df)

# 7. Generate report
reporter = ReportGenerator(output_dir='outputs')
reporter.generate_report(explanations, scores_df, clusters, model_name='gpt2')
```

### Loading Cached Results

```python
from head_explain import HeadExplainer
import pandas as pd
import json

# Load existing explanations
explanations = HeadExplainer.load_explanations('outputs/explanations.jsonl')

# Load existing scores
scores_df = pd.read_parquet('outputs/scores.parquet')

# Load existing clusters
with open('outputs/clusters.json', 'r') as f:
    clusters = json.load(f)
```

## Attribution

This implementation is based on OpenAI's neuron explainer methodology:

- Original paper: [Language models can explain neurons in language models](https://openai.com/index/language-models-can-explain-neurons-in-language-models/)
- Original code: [openai/automated-interpretability](https://github.com/openai/automated-interpretability)

Uses TransformerLens for model instrumentation:

- Documentation: [TransformerLens](https://transformerlensorg.github.io/TransformerLens/)
- Repository: [neelnanda-io/TransformerLens](https://github.com/neelnanda-io/TransformerLens)
