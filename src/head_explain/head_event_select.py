"""
Event selection for attention head analysis.

This module selects salient positions where attention heads show strong activation,
following OpenAI's approach of identifying key activation sites for analysis.

References:
- Adapted from OpenAI's automated-interpretability event selection
  https://github.com/openai/automated-interpretability
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class HeadEvent:
    """
    A salient activation event for an attention head.
    
    Attributes:
        layer: Layer index
        head: Head index
        position: Token position where head activates
        value_norm: Value output norm at this position
        tokens: Token IDs in sequence
        text: Original text
        attention_pattern: Attention weights from this position
        context_before: Text before query token
        query_token: The token at this position
        context_after: Text after query token
        top_attended_tokens: List of (token, position, weight) tuples
    """
    layer: int
    head: int
    position: int
    value_norm: float
    tokens: List[int]
    text: str
    attention_pattern: np.ndarray
    context_before: str
    query_token: str
    context_after: str
    top_attended_tokens: List[Tuple[str, int, float]]


def categorize_token(token: str) -> str:
    """
    Categorize a token by type.
    
    Returns:
        Category string: 'open_bracket', 'close_bracket', 'quote', 'number',
                        'punctuation', 'word', 'whitespace', etc.
    """
    token = token.strip()
    
    if not token:
        return 'whitespace'
    
    # Brackets and braces
    if token in '([{':
        return 'open_bracket'
    if token in ')]}':
        return 'close_bracket'
    
    # Quotes
    if token in ['"', "'", '"', '"', '`']:
        return 'quote'
    
    # Punctuation
    if token in '.,;:!?':
        return 'punctuation'
    
    # Numbers/dates
    if re.match(r'^\d+$', token):
        return 'number'
    
    # Operators
    if token in '+-*/=<>':
        return 'operator'
    
    # Otherwise it's probably a word
    return 'word'


def analyze_attention_pattern(
    attention_weights: np.ndarray,
    tokens: List[str],
    query_pos: int,
    top_k: int = 5
) -> Tuple[List[Tuple[str, int, float]], Dict[str, int]]:
    """
    Analyze attention pattern to identify what the head attends to.
    
    Args:
        attention_weights: Attention weights from query position [seq_len]
        tokens: Token strings
        query_pos: Query position
        top_k: Number of top attended tokens to return
        
    Returns:
        (top_attended_tokens, category_counts)
        - top_attended_tokens: List of (token, position, weight) tuples
        - category_counts: Dict mapping categories to counts
    """
    # Get top-k attended positions
    top_indices = np.argsort(attention_weights)[-top_k:][::-1]
    
    top_attended = []
    categories = []
    
    for idx in top_indices:
        if idx < len(tokens):
            token = tokens[idx]
            weight = float(attention_weights[idx])
            top_attended.append((token, int(idx), weight))
            
            # Categorize
            category = categorize_token(token)
            categories.append(category)
    
    # Count categories
    category_counts = Counter(categories)
    
    # Add special position-based categories
    if len(top_attended) > 0:
        top_pos = top_attended[0][1]
        
        # Check for common patterns
        if top_pos == query_pos - 1:
            category_counts['prev_token'] += 1
        if top_pos == 0:
            category_counts['first_token'] += 1
        if top_pos == query_pos:
            category_counts['self_attention'] += 1
    
    return top_attended, dict(category_counts)


def select_events(
    cache_df: pd.DataFrame,
    tokenizer_fn,
    topk: int = 200,
    min_value_norm: float = 0.0,
    context_window: int = 30
) -> Dict[Tuple[int, int], List[HeadEvent]]:
    """
    Select top-k salient events for each attention head.
    
    This follows OpenAI's approach of selecting activation sites based on
    magnitude, then extracting context for explanation generation.
    
    Args:
        cache_df: DataFrame with cached activations from tl_instrument
        tokenizer_fn: Function to convert token IDs to strings
        topk: Number of top events to keep per head
        min_value_norm: Minimum value norm to consider
        context_window: Number of tokens to include before/after query
        
    Returns:
        Dict mapping (layer, head) to list of HeadEvent objects
        
    References:
        Adapted from OpenAI's automated-interpretability activation selection
        https://github.com/openai/automated-interpretability
    """
    logger.info(f"Selecting top-{topk} events per head...")
    
    # Filter by minimum activation
    if min_value_norm > 0:
        cache_df = cache_df[cache_df['value_norm'] >= min_value_norm]
    
    events_by_head = defaultdict(list)
    
    # Group by (layer, head)
    grouped = cache_df.groupby(['layer', 'head'])
    
    for (layer, head), group in grouped:
        # Sort by value_norm and take top-k
        top_activations = group.nlargest(topk, 'value_norm')
        
        for _, row in top_activations.iterrows():
            layer_idx = int(row['layer'])
            head_idx = int(row['head'])
            position = int(row['position'])
            value_norm = float(row['value_norm'])
            tokens = row['tokens']
            text = row['text']
            attention_pattern = row['attention_pattern']
            
            # Convert tokens to strings
            token_strs = [tokenizer_fn(tid) for tid in tokens]
            
            # Extract context
            start_ctx = max(0, position - context_window)
            end_ctx = min(len(tokens), position + context_window + 1)
            
            context_before = ''.join(token_strs[start_ctx:position])
            query_token = token_strs[position] if position < len(token_strs) else ''
            context_after = ''.join(token_strs[position + 1:end_ctx])
            
            # Analyze attention pattern
            top_attended, _ = analyze_attention_pattern(
                attention_pattern,
                token_strs,
                position,
                top_k=5
            )
            
            event = HeadEvent(
                layer=layer_idx,
                head=head_idx,
                position=position,
                value_norm=value_norm,
                tokens=tokens,
                text=text,
                attention_pattern=attention_pattern,
                context_before=context_before,
                query_token=query_token,
                context_after=context_after,
                top_attended_tokens=top_attended
            )
            
            events_by_head[(layer_idx, head_idx)].append(event)
    
    logger.info(f"Selected events for {len(events_by_head)} heads")
    
    # Log statistics
    total_events = sum(len(events) for events in events_by_head.values())
    logger.info(f"Total events: {total_events}")
    logger.info(f"Average events per head: {total_events / len(events_by_head):.1f}")
    
    return dict(events_by_head)


def deduplicate_events(
    events: List[HeadEvent],
    max_per_category: int = 3,
    max_total: int = 10
) -> List[HeadEvent]:
    """
    Deduplicate events to get diverse examples.
    
    This ensures we show the explainer a variety of patterns, not just
    repetitions of the same behavior.
    
    Args:
        events: List of HeadEvent objects
        max_per_category: Maximum events per attention target category
        max_total: Maximum total events to return
        
    Returns:
        Deduplicated list of events
    """
    if len(events) <= max_total:
        return events
    
    # Categorize events by what they attend to
    categorized = defaultdict(list)
    
    for event in events:
        if len(event.top_attended_tokens) > 0:
            top_token = event.top_attended_tokens[0][0]
            category = categorize_token(top_token)
            categorized[category].append(event)
        else:
            categorized['unknown'].append(event)
    
    # Sample from each category
    selected = []
    
    for category, cat_events in categorized.items():
        # Sort by value_norm and take top examples
        cat_events.sort(key=lambda e: e.value_norm, reverse=True)
        selected.extend(cat_events[:max_per_category])
    
    # Sort by value_norm and take top max_total
    selected.sort(key=lambda e: e.value_norm, reverse=True)
    
    return selected[:max_total]


def compute_attention_statistics(
    events: List[HeadEvent]
) -> Dict[str, float]:
    """
    Compute summary statistics about attention patterns.
    
    Args:
        events: List of HeadEvent objects
        
    Returns:
        Dict with percentage statistics for different attention patterns
    """
    if not events:
        return {
            'pct_prev': 0.0,
            'pct_open_bracket': 0.0,
            'pct_quote': 0.0,
            'pct_first': 0.0,
            'pct_self': 0.0,
            'pct_other': 100.0
        }
    
    counts = defaultdict(int)
    total = len(events)
    
    for event in events:
        if len(event.top_attended_tokens) == 0:
            counts['other'] += 1
            continue
        
        top_token, top_pos, _ = event.top_attended_tokens[0]
        category = categorize_token(top_token)
        
        # Check position-based patterns
        if top_pos == event.position - 1:
            counts['prev'] += 1
        elif top_pos == 0:
            counts['first'] += 1
        elif top_pos == event.position:
            counts['self'] += 1
        elif category == 'open_bracket':
            counts['open_bracket'] += 1
        elif category == 'quote':
            counts['quote'] += 1
        else:
            counts['other'] += 1
    
    # Convert to percentages
    stats = {
        'pct_prev': (counts['prev'] / total) * 100,
        'pct_open_bracket': (counts['open_bracket'] / total) * 100,
        'pct_quote': (counts['quote'] / total) * 100,
        'pct_first': (counts['first'] / total) * 100,
        'pct_self': (counts['self'] / total) * 100,
        'pct_other': (counts['other'] / total) * 100,
    }
    
    return stats
