# head-explain

<p align="center">
  <img src="static/images/logo.png" alt="head-explain logo" width="400"/>
</p>

Automated interpretability for transformer attention heads using LLM-based explanations.

## Overview

`head-explain` is a complete pipeline for understanding what attention heads in transformer models are doing. It automatically:

1. Samples diverse text from corpora (WikiText, StackExchange)
2. Instruments attention heads using TransformerLens
3. Selects salient events based on head activations
4. Generates natural language explanations via OpenAI API
5. Scores explanations through simulation
6. Clusters similar explanations
7. Produces comprehensive reports

This implementation is based on OpenAI's neuron explainer methodology, adapted for attention mechanisms.

## System Requirements

**⚠️ GPU Recommended**: This package requires significant computational resources:

- **GPU**: CUDA-compatible GPU strongly recommended (CPU execution will be extremely slow)
- **Memory**: Minimum 16GB RAM, 20GB+ recommended for larger models
- **VRAM**: 8GB+ GPU memory for GPT-2, 16GB+ for larger models
- **Storage**: Several GB for model weights and cached activations

**Note**: Running on CPU is not recommended for production use.

## Installation

```bash
cd Head-explain
pip install -e .
```

## Quick Start

Set up your OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key-here"
```

Run the pipeline:

```bash
head-explain \
  --model gpt2 \
  --sources wikitext \
  --windows 1500 \
  --topk 200 \
  --max-heads 200 \
  --openai-model gpt-4o-mini \
  --outdir outputs/
```

## Command-Line Interface

### Model Configuration

- `--model`: Transformer model to analyze (default: `gpt2`)
  - Options: `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`
- `--device`: Device to use (default: `cuda`)

### Data Sources

- `--sources`: Comma-separated data sources (default: `wikitext`)
  - Options: `wikitext`, `stackexchange`, or both
- `--stackexchange-dir`: Path to processed StackExchange data
- `--windows`: Number of text windows to sample (default: 1500)
- `--window-len`: Length of each window in tokens (default: 192)

### Analysis Parameters

- `--topk`: Top-K salient events per head (default: 200)
- `--max-heads`: Maximum number of heads to analyze (default: 200)
- `--openai-model`: OpenAI model for explanations (default: `gpt-4o-mini`)
- `--embedding-model`: Sentence transformer for clustering (default: `all-MiniLM-L6-v2`)
- `--min-cluster-size`: Minimum HDBSCAN cluster size (default: 5)

### Output

- `--outdir`: Output directory for results (default: `outputs/`)
- `--verbose`: Enable verbose logging

### Pipeline Control

Skip steps to reuse cached results:

- `--skip-cache`: Use existing activation cache
- `--skip-explain`: Use existing explanations
- `--skip-simulate`: Use existing simulation scores
- `--skip-cluster`: Use existing clusters

## Usage Examples

### Basic Analysis

```bash
head-explain --model gpt2 --sources wikitext --outdir outputs/
```

### Multi-Source Analysis

```bash
head-explain \
  --model gpt2 \
  --sources wikitext,stackexchange \
  --stackexchange-dir /path/to/stackexchange/out_dir \
  --outdir outputs/
```

### Larger Model with More Comprehensive Analysis

```bash
head-explain \
  --model gpt2-medium \
  --sources wikitext \
  --windows 3000 \
  --topk 300 \
  --max-heads 400 \
  --openai-model gpt-4o \
  --outdir outputs_medium/
```

### Re-run Clustering Only

```bash
head-explain \
  --model gpt2 \
  --sources wikitext \
  --outdir outputs/ \
  --skip-cache \
  --skip-explain \
  --skip-simulate \
  --min-cluster-size 3
```

## Pipeline Details

### 1. Data Sampling

The pipeline samples diverse text windows from configured sources:

- **WikiText-103**: Automatically downloaded via HuggingFace
- **StackExchange**: Optional, requires manual preparation

Text is cleaned while preserving structural elements, and windows are sampled to ensure diversity.

### 2. Model Instrumentation

Uses TransformerLens to instrument the model with hooks at:

- `blocks.{L}.attn.hook_z` for value outputs
- `blocks.{L}.attn.hook_pattern` for attention patterns

Activations are cached efficiently in Parquet format.

### 3. Event Selection

Selects salient events per head based on:

- Value output L2 norms
- Top-K positions per head
- Attention pattern analysis
- Context extraction (±30 tokens)
- Deduplication

### 4. Explanation Generation

Uses OpenAI's API to generate natural language explanations:

- Jinja2 templates for flexible prompting
- JSON mode for structured outputs
- Batch processing for efficiency
- Generates positive and negative test cases

### 5. Simulation and Scoring

Tests explanations by:

- Running test cases through the model
- Measuring head activations
- Computing effect sizes (Cohen's d-like metric)
- Scoring based on positive vs negative activation differences

### 6. Clustering

Groups similar explanations using:

- Sentence-BERT embeddings (`all-MiniLM-L6-v2`)
- HDBSCAN clustering
- OpenAI-based canonical labels for clusters

### 7. Report Generation

Produces comprehensive reports including:

- Summary statistics
- Top clusters with canonical labels
- Best scoring explanations
- Methodology and references
- Known limitations

## Output Files

The pipeline generates:

- `raw_events.parquet`: Cached attention head activations
- `explanations.jsonl`: Generated explanations for each head
- `scores.parquet`: Simulation scores
- `clusters.json`: Clustered explanations
- `report.md`: Comprehensive Markdown report
- `summary.csv`: CSV summary with scores

## Data Preparation

### WikiText-103

No manual setup required. Automatically downloaded via HuggingFace datasets.

### StackExchange (Optional)

1. Clone and setup:

```bash
git clone https://github.com/EleutherAI/stackexchange-dataset
cd stackexchange-dataset
pip install -r requirements.txt
```

2. Download and process:

```bash
python main.py \
  --names stackoverflow,unix.stackexchange \
  --out_format zip \
  --min_score 3 \
  --max_responses 3
```

3. Use in pipeline:

```bash
head-explain \
  --sources stackexchange \
  --stackexchange-dir /path/to/stackexchange/out_dir
```

## Memory Management

Tips for managing memory usage:

- Start with smaller models (`gpt2`) before scaling
- Reduce `--windows` and `--max-heads` for lower memory
- Use `--skip-*` flags to avoid recomputing expensive steps
- Monitor GPU memory with `nvidia-smi`
- Consider batch processing with multiple runs

## Troubleshooting

### CUDA Out of Memory

- Reduce `--windows` and `--window-len`
- Use a smaller model
- Lower `--max-heads`

### Slow Execution

- Ensure GPU is being used (`--device cuda`)
- Check GPU utilization with `nvidia-smi`
- Reduce dataset size

### OpenAI API Errors

- Verify `OPENAI_API_KEY` is set
- Check API quota and rate limits
- Try a different model with `--openai-model`

## API Reference

See the [modules documentation](modules.md) for detailed API reference.

## References

This implementation is based on:

- [OpenAI: Language models can explain neurons in language models](https://openai.com/index/language-models-can-explain-neurons-in-language-models/)
- [OpenAI automated-interpretability](https://github.com/openai/automated-interpretability)
- [TransformerLens](https://transformerlensorg.github.io/TransformerLens/)
- [HDBSCAN clustering](https://hdbscan.readthedocs.io/)

## Citation

If you use this code, please cite the original OpenAI work:

```bibtex
@article{bills2023language,
  title={Language models can explain neurons in language models},
  author={Bills, Steven and Cammarata, Nick and Mossing, Dan and Tillman, Henk and Gao, Leo and Goh, Gabriel and Sutskever, Ilya and Leike, Jan and Wu, Jeff and Saunders, William},
  journal={OpenAI Blog},
  year={2023}
}
```

And reference TransformerLens:

```bibtex
@software{nanda2022transformerlens,
  author = {Nanda, Neel and others},
  title = {TransformerLens},
  year = {2022},
  publisher = {GitHub},
  url = {https://github.com/neelnanda-io/TransformerLens}
}
```

## License

MIT License
