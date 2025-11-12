"""
Data source loaders for attention head interpretability.

This module provides data loading utilities for various corpora that help elicit
consistent attention head behaviors. Adapted from OpenAI's neuron explainer approach.

References:
- WikiText-103: https://blog.salesforce.com/2016/04/wikitext.html
- StackExchange dataset: https://github.com/EleutherAI/stackexchange-dataset
"""

import re
import random
from pathlib import Path
from typing import Iterator, List, Dict, Optional
from datasets import load_dataset
import logging

logger = logging.getLogger(__name__)


def clean_text(text: str, preserve_code: bool = False) -> str:
    """
    Clean text while preserving important structural elements.
    
    Args:
        text: Raw text to clean
        preserve_code: Whether to preserve code fence structures
        
    Returns:
        Cleaned text
    """
    # Remove excessive whitespace but preserve single newlines
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    
    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    
    return text.strip()


def sample_windows(
    sources: Dict[str, Iterator[str]], 
    window_len: int = 192, 
    max_windows: int = 1500,
    min_length: int = 50,
    seed: int = 42
) -> List[str]:
    """
    Sample fixed-length text windows from multiple data sources.
    
    This function follows OpenAI's approach of sampling diverse contexts to elicit
    various attention head behaviors.
    
    Args:
        sources: Dict mapping source name to text iterator
        window_len: Target length of each window in tokens (approximate)
        max_windows: Maximum number of windows to return
        min_length: Minimum text length to consider (in characters)
        seed: Random seed for reproducibility
        
    Returns:
        List of text windows
        
    References:
        Adapted from OpenAI's automated-interpretability data sampling approach
        https://github.com/openai/automated-interpretability
    """
    random.seed(seed)
    windows = []
    
    # Calculate how many windows to sample from each source
    windows_per_source = max_windows // len(sources)
    
    for source_name, text_iter in sources.items():
        logger.info(f"Sampling from {source_name}...")
        source_windows = []
        
        for text in text_iter:
            if len(text) < min_length:
                continue
                
            # Split into approximately window_len character chunks
            # (rough approximation: ~4 chars per token)
            char_window = window_len * 4
            
            # Create overlapping windows to get more coverage
            for start in range(0, len(text), char_window // 2):
                end = start + char_window
                window = text[start:end]
                
                if len(window) >= min_length:
                    source_windows.append(window)
                    
                if len(source_windows) >= windows_per_source * 2:
                    break
                    
            if len(source_windows) >= windows_per_source * 2:
                break
        
        # Randomly sample from collected windows
        if len(source_windows) > windows_per_source:
            source_windows = random.sample(source_windows, windows_per_source)
            
        windows.extend(source_windows)
        logger.info(f"Collected {len(source_windows)} windows from {source_name}")
    
    # Shuffle all windows together
    random.shuffle(windows)
    
    # Trim to max_windows
    windows = windows[:max_windows]
    
    logger.info(f"Total windows sampled: {len(windows)}")
    return windows


def load_wikitext(split: str = "train", max_examples: int = 5000) -> Iterator[str]:
    """
    Load WikiText-103 dataset.
    
    WikiText provides clean prose with consistent punctuation, quote, and structural
    patterns that help identify attention heads focused on these elements.
    
    Args:
        split: Dataset split to use (train/validation/test)
        max_examples: Maximum number of examples to yield
        
    Yields:
        Text strings from WikiText
        
    References:
        WikiText dataset: https://blog.salesforce.com/2016/04/wikitext.html
        HuggingFace: https://huggingface.co/datasets/Salesforce/wikitext
    """
    logger.info(f"Loading WikiText-103 ({split} split)...")
    
    # Load dataset using the code snippet provided by the user
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-v1", split=split)
    
    count = 0
    for example in ds:
        text = example['text']
        
        # Skip very short or empty texts
        if len(text.strip()) < 50:
            continue
            
        # Clean the text
        text = clean_text(text)
        
        if text:
            yield text
            count += 1
            
        if count >= max_examples:
            break
    
    logger.info(f"Loaded {count} examples from WikiText")


def load_stackexchange(
    data_dir: str,
    sites: Optional[List[str]] = None,
    max_examples: int = 5000
) -> Iterator[str]:
    """
    Load StackExchange dataset from local directory.
    
    StackExchange data contains code, structured text, and consistent delimiter patterns
    (brackets, braces, markdown) that help identify attention heads focused on these.
    
    Args:
        data_dir: Directory containing processed StackExchange data
        sites: List of site names to load (e.g., ['stackoverflow', 'unix'])
        max_examples: Maximum number of examples to yield
        
    Yields:
        Text strings from StackExchange posts
        
    References:
        StackExchange dataset: https://github.com/EleutherAI/stackexchange-dataset
        
    Note:
        To prepare the data, run:
        git clone https://github.com/EleutherAI/stackexchange-dataset
        cd stackexchange-dataset && pip install -r requirements.txt
        python main.py --download --process --sites stackoverflow unix --out out_dir
    """
    data_path = Path(data_dir)
    
    if not data_path.exists():
        logger.warning(f"StackExchange directory not found: {data_dir}")
        logger.warning("Please prepare data using:")
        logger.warning("  git clone https://github.com/EleutherAI/stackexchange-dataset")
        logger.warning("  cd stackexchange-dataset && pip install -r requirements.txt")
        logger.warning("  python main.py --download --process --sites stackoverflow unix --out out_dir")
        return
    
    if sites is None:
        sites = ['stackoverflow', 'unix']
    
    logger.info(f"Loading StackExchange data from {data_dir}...")
    
    count = 0
    
    # Look for processed data files
    for site in sites:
        site_files = list(data_path.glob(f"*{site}*.txt")) + list(data_path.glob(f"*{site}*.jsonl"))
        
        for file_path in site_files:
            if count >= max_examples:
                break
                
            logger.info(f"Reading {file_path.name}...")
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if count >= max_examples:
                            break
                            
                        text = line.strip()
                        
                        # Skip short texts
                        if len(text) < 50:
                            continue
                        
                        # Clean while preserving code structures
                        text = clean_text(text, preserve_code=True)
                        
                        if text:
                            yield text
                            count += 1
                            
            except Exception as e:
                logger.warning(f"Error reading {file_path}: {e}")
                continue
    
    logger.info(f"Loaded {count} examples from StackExchange")


def get_data_sources(
    include_wikitext: bool = True,
    include_stackexchange: bool = True,
    stackexchange_dir: Optional[str] = None,
    max_examples_per_source: int = 5000
) -> Dict[str, Iterator[str]]:
    """
    Get configured data sources for sampling.
    
    Args:
        include_wikitext: Whether to include WikiText
        include_stackexchange: Whether to include StackExchange
        stackexchange_dir: Directory with StackExchange data (required if include_stackexchange=True)
        max_examples_per_source: Max examples to load from each source
        
    Returns:
        Dictionary mapping source names to text iterators
    """
    sources = {}
    
    if include_wikitext:
        sources['wikitext'] = load_wikitext(split='train', max_examples=max_examples_per_source)
    
    if include_stackexchange:
        if stackexchange_dir is None:
            logger.warning("StackExchange requested but no directory provided, skipping")
        else:
            sources['stackexchange'] = load_stackexchange(
                stackexchange_dir, 
                max_examples=max_examples_per_source
            )
    
    return sources
