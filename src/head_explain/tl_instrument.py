"""
TransformerLens instrumentation for attention head analysis.

This module uses TransformerLens hooks to capture attention head activations,
value outputs, and attention patterns during forward passes.

References:
- TransformerLens documentation: https://transformerlensorg.github.io/TransformerLens/
- Adapted from OpenAI's automated-interpretability activation caching approach
  https://github.com/openai/automated-interpretability
"""

import torch
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import logging
from tqdm import tqdm

try:
    from transformer_lens import HookedTransformer
except ImportError:
    HookedTransformer = None
    logging.warning("TransformerLens not installed. Install with: pip install transformer-lens")

logger = logging.getLogger(__name__)


@dataclass
class HeadActivationRecord:
    """
    Record of attention head activation at a specific position.
    
    Attributes:
        layer: Layer index
        head: Head index within layer
        position: Token position in sequence
        value_norm: L2 norm of value output vector
        tokens: Token IDs in the sequence
        attention_pattern: Attention weights from this position
        text: Original text
    """
    layer: int
    head: int
    position: int
    value_norm: float
    tokens: List[int]
    attention_pattern: np.ndarray
    text: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for DataFrame storage."""
        return {
            'layer': self.layer,
            'head': self.head,
            'position': self.position,
            'value_norm': self.value_norm,
            'tokens': self.tokens,
            'attention_pattern': self.attention_pattern,
            'text': self.text,
        }


class HeadInstrumentor:
    """
    Instrument a transformer model to capture attention head activations.
    
    This class uses TransformerLens hooks to efficiently cache activations
    during forward passes, following the methodology from OpenAI's neuron
    explainer but adapted for attention heads.
    
    References:
        - TransformerLens HookedTransformer: https://transformerlensorg.github.io/TransformerLens/
        - OpenAI activation recording: https://github.com/openai/automated-interpretability
    """
    
    def __init__(self, model_name: str = "gpt2", device: str = "cuda"):
        """
        Initialize the instrumentor.
        
        Args:
            model_name: Name of model to load (e.g., "gpt2", "gpt2-medium")
            device: Device to run on ("cuda" or "cpu")
        """
        if HookedTransformer is None:
            raise ImportError("TransformerLens required. Install with: pip install transformer-lens")
        
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Loading {model_name} on {self.device}...")
        self.model = HookedTransformer.from_pretrained(
            model_name,
            device=self.device
        )
        
        self.n_layers = self.model.cfg.n_layers
        self.n_heads = self.model.cfg.n_heads
        
        logger.info(f"Loaded {model_name}: {self.n_layers} layers, {self.n_heads} heads per layer")
        
        # Storage for activations
        self.value_outputs = {}  # (layer, head, position) -> tensor
        self.attention_patterns = {}  # (layer, head, position) -> attention weights
    
    def _hook_value_outputs(self, layer_idx: int):
        """
        Create hook function to capture value outputs for a layer.
        
        TransformerLens hook point: blocks.{L}.attn.hook_z
        This captures the output after heads are computed but before concatenation.
        """
        def hook_fn(activations, hook):
            # activations shape: [batch, pos, n_heads, d_head]
            # We want the norm per head per position
            batch_size, seq_len, n_heads, d_head = activations.shape
            
            # Compute L2 norm over d_head dimension
            norms = torch.norm(activations, dim=-1)  # [batch, pos, n_heads]
            
            # Store for each head
            for head_idx in range(n_heads):
                key = (layer_idx, head_idx)
                if key not in self.value_outputs:
                    self.value_outputs[key] = []
                self.value_outputs[key].append(norms[0, :, head_idx].cpu().numpy())
            
            return activations
        
        return hook_fn
    
    def _hook_attention_patterns(self, layer_idx: int):
        """
        Create hook function to capture attention patterns for a layer.
        
        TransformerLens hook point: blocks.{L}.attn.hook_pattern
        This captures the attention probabilities after softmax.
        """
        def hook_fn(pattern, hook):
            # pattern shape: [batch, n_heads, query_pos, key_pos]
            batch_size, n_heads, query_len, key_len = pattern.shape
            
            # Store for each head
            for head_idx in range(n_heads):
                key = (layer_idx, head_idx)
                if key not in self.attention_patterns:
                    self.attention_patterns[key] = []
                self.attention_patterns[key].append(pattern[0, head_idx].cpu().numpy())
            
            return pattern
        
        return hook_fn
    
    def run_and_cache(
        self,
        texts: List[str],
        max_length: int = 256,
        batch_size: int = 1
    ) -> pd.DataFrame:
        """
        Run model on texts and cache head activations.
        
        This method instruments the model with hooks to capture value output norms
        and attention patterns for all heads at all positions.
        
        Args:
            texts: List of text strings to process
            max_length: Maximum sequence length
            batch_size: Batch size (currently only supports 1)
            
        Returns:
            DataFrame with columns: layer, head, position, value_norm, 
                                   attention_pattern, tokens, text
        
        References:
            Adapted from OpenAI's activation caching in neuron-explainer
            https://github.com/openai/automated-interpretability
        """
        if batch_size != 1:
            logger.warning("Currently only batch_size=1 is supported")
            batch_size = 1
        
        # Reset storage
        self.value_outputs = {}
        self.attention_patterns = {}
        
        # Register hooks
        hook_handles = []
        for layer_idx in range(self.n_layers):
            # Hook for value outputs (using hook_z which is post-head computation)
            z_hook_name = f"blocks.{layer_idx}.attn.hook_z"
            handle = self.model.add_hook(z_hook_name, self._hook_value_outputs(layer_idx))
            if handle is None:
                logger.warning(f"Failed to register value output hook for layer {layer_idx}")
            hook_handles.append(handle)
            
            # Hook for attention patterns
            pattern_hook_name = f"blocks.{layer_idx}.attn.hook_pattern"
            handle = self.model.add_hook(pattern_hook_name, self._hook_attention_patterns(layer_idx))
            if handle is None:
                logger.warning(f"Failed to register attention pattern hook for layer {layer_idx}")
            hook_handles.append(handle)
        
        # Process texts
        records = []
        
        logger.info(f"Processing {len(texts)} texts...")
        for text in tqdm(texts, desc="Running model"):
            # Reset per-text storage
            for key in self.value_outputs:
                self.value_outputs[key] = []
            for key in self.attention_patterns:
                self.attention_patterns[key] = []
            
            # Tokenize
            tokens = self.model.to_tokens(text, prepend_bos=True)
            if tokens.shape[1] > max_length:
                tokens = tokens[:, :max_length]
            
            # Forward pass (hooks will capture activations)
            with torch.no_grad():
                _ = self.model(tokens)
            
            # Extract and store records
            seq_len = tokens.shape[1]
            token_list = tokens[0].cpu().tolist()
            
            for layer_idx in range(self.n_layers):
                for head_idx in range(self.n_heads):
                    key = (layer_idx, head_idx)
                    
                    if key not in self.value_outputs or not self.value_outputs[key]:
                        continue
                    
                    v_norms = self.value_outputs[key][0]  # [seq_len]
                    attn_pattern = self.attention_patterns[key][0]  # [seq_len, seq_len]
                    
                    # Create record for each position
                    for pos in range(seq_len):
                        record = HeadActivationRecord(
                            layer=layer_idx,
                            head=head_idx,
                            position=pos,
                            value_norm=float(v_norms[pos]),
                            tokens=token_list,
                            attention_pattern=attn_pattern[pos],  # Attention from this position
                            text=text
                        )
                        records.append(record.to_dict())
        
        # Remove hooks
        for handle in hook_handles:
            if handle is not None:
                handle.remove()
        
        # Convert to DataFrame
        df = pd.DataFrame(records)
        
        logger.info(f"Cached {len(df)} activation records")
        logger.info(f"  Unique texts: {df['text'].nunique()}")
        logger.info(f"  Layers: {df['layer'].nunique()}")
        logger.info(f"  Heads per layer: {df['head'].nunique()}")
        
        return df
    
    def save_cache(self, df: pd.DataFrame, output_path: str):
        """Save cached activations to parquet file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved cache to {output_path}")
    
    def get_token_str(self, token_id: int) -> str:
        """Convert token ID to string."""
        return self.model.to_string(token_id)
    
    def get_tokens_str(self, token_ids: List[int]) -> List[str]:
        """Convert list of token IDs to strings."""
        return [self.get_token_str(tid) for tid in token_ids]


def load_cache(cache_path: str) -> pd.DataFrame:
    """Load cached activations from parquet file."""
    df = pd.read_parquet(cache_path)
    logger.info(f"Loaded {len(df)} records from {cache_path}")
    return df
