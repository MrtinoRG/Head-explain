"""
Simulation and scoring for attention head explanations.

This module tests generated explanations by running the model on positive/negative
test cases and measuring activation differences, following OpenAI's methodology.

References:
- OpenAI's "Language models can explain neurons in language models"
  https://openai.com/index/language-models-can-explain-neurons-in-language-models/
- OpenAI automated-interpretability scoring approach
  https://github.com/openai/automated-interpretability
"""

import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging

from .head_explainer import HeadExplanation

logger = logging.getLogger(__name__)


@dataclass
class SimulationScore:
    """
    Score for an explanation based on simulation.
    
    Attributes:
        layer: Layer index
        head: Head index
        sim_score: Standardized score (pos_mean - neg_mean) / pooled_std
        pos_mean: Mean activation on positive examples
        neg_mean: Mean activation on negative examples
        pos_std: Std of activation on positive examples
        neg_std: Std of activation on negative examples
        n_positives: Number of positive test cases
        n_negatives: Number of negative test cases
    """
    layer: int
    head: int
    sim_score: float
    pos_mean: float
    neg_mean: float
    pos_std: float
    neg_std: float
    n_positives: int
    n_negatives: int
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'layer': self.layer,
            'head': self.head,
            'sim_score': self.sim_score,
            'pos_mean': self.pos_mean,
            'neg_mean': self.neg_mean,
            'pos_std': self.pos_std,
            'neg_std': self.neg_std,
            'n_positives': self.n_positives,
            'n_negatives': self.n_negatives,
        }


class HeadSimulator:
    """
    Simulate and score attention head explanations.
    
    This follows OpenAI's approach: run the model on test cases and measure
    whether the head activations match the predicted behavior.
    
    References:
        - OpenAI neuron explainer scoring: https://github.com/openai/automated-interpretability
    """
    
    def __init__(self, instrumentor):
        """
        Initialize the simulator.
        
        Args:
            instrumentor: HeadInstrumentor instance for running model
        """
        self.instrumentor = instrumentor
        self.model = instrumentor.model
        self.device = instrumentor.device
        
        logger.info("Initialized HeadSimulator")
    
    def _get_head_activation(
        self,
        text: str,
        layer: int,
        head: int,
        probe_position: int = -1
    ) -> float:
        """
        Get activation (value output norm) for a specific head at a position.
        
        Args:
            text: Input text
            layer: Layer index
            head: Head index
            probe_position: Position to probe (-1 for last token)
            
        Returns:
            Value output norm
        """
        # Tokenize
        tokens = self.model.to_tokens(text, prepend_bos=True)
        
        # Determine probe position
        if probe_position == -1:
            probe_position = tokens.shape[1] - 1
        
        # Storage for activation
        activation = None
        
        def hook_fn(activations, hook):
            nonlocal activation
            # activations shape: [batch, pos, n_heads, d_head]
            # Get norm at probe position for this head
            norm = torch.norm(activations[0, probe_position, head, :])
            activation = float(norm.cpu())
            return activations
        
        # Add hook
        hook_name = f"blocks.{layer}.attn.hook_z"
        with self.model.hooks(fwd_hooks=[(hook_name, hook_fn)]):
            with torch.no_grad():
                _ = self.model(tokens)
        
        return activation if activation is not None else 0.0
    
    def _get_attention_to_target(
        self,
        text: str,
        layer: int,
        head: int,
        probe_position: int = -1,
        target_position: int = -2
    ) -> float:
        """
        Get attention weight from probe position to target position.
        
        Args:
            text: Input text
            layer: Layer index
            head: Head index
            probe_position: Query position (-1 for last token)
            target_position: Key position (-2 for second-to-last token)
            
        Returns:
            Attention weight
        """
        # Tokenize
        tokens = self.model.to_tokens(text, prepend_bos=True)
        seq_len = tokens.shape[1]
        
        # Resolve negative indices
        if probe_position < 0:
            probe_position = seq_len + probe_position
        if target_position < 0:
            target_position = seq_len + target_position
        
        # Storage for attention
        attention_weight = None
        
        def hook_fn(pattern, hook):
            nonlocal attention_weight
            # pattern shape: [batch, n_heads, query_pos, key_pos]
            weight = pattern[0, head, probe_position, target_position]
            attention_weight = float(weight.cpu())
            return pattern
        
        # Add hook
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        with self.model.hooks(fwd_hooks=[(hook_name, hook_fn)]):
            with torch.no_grad():
                _ = self.model(tokens)
        
        return attention_weight if attention_weight is not None else 0.0
    
    def simulate_explanation(
        self,
        explanation: HeadExplanation,
        use_activation: bool = True,
        probe_position: int = -1
    ) -> SimulationScore:
        """
        Simulate an explanation by testing on positive/negative cases.
        
        This follows OpenAI's methodology: measure activation differences
        between positive and negative test cases to score the explanation.
        
        Args:
            explanation: HeadExplanation to test
            use_activation: If True, use value norm; if False, use attention weight
            probe_position: Position to probe (-1 for last token)
            
        Returns:
            SimulationScore
            
        References:
            Adapted from OpenAI's automated-interpretability scoring
            https://github.com/openai/automated-interpretability
        """
        logger.info(
            f"Simulating layer {explanation.layer}, head {explanation.head}..."
        )
        
        layer = explanation.layer
        head = explanation.head
        
        # Collect activations on positive examples
        pos_activations = []
        for text in explanation.positives:
            try:
                activation = self._get_head_activation(
                    text, layer, head, probe_position
                )
                pos_activations.append(activation)
            except Exception as e:
                logger.warning(f"Error on positive example: {e}")
        
        # Collect activations on negative examples
        neg_activations = []
        for text in explanation.negatives:
            try:
                activation = self._get_head_activation(
                    text, layer, head, probe_position
                )
                neg_activations.append(activation)
            except Exception as e:
                logger.warning(f"Error on negative example: {e}")
        
        # Compute statistics
        if len(pos_activations) == 0 or len(neg_activations) == 0:
            logger.warning("Not enough test cases for scoring")
            return SimulationScore(
                layer=layer,
                head=head,
                sim_score=0.0,
                pos_mean=0.0,
                neg_mean=0.0,
                pos_std=0.0,
                neg_std=0.0,
                n_positives=len(pos_activations),
                n_negatives=len(neg_activations)
            )
        
        pos_mean = np.mean(pos_activations)
        neg_mean = np.mean(neg_activations)
        pos_std = np.std(pos_activations)
        neg_std = np.std(neg_activations)
        
        # Pooled standard deviation
        n_pos = len(pos_activations)
        n_neg = len(neg_activations)
        pooled_var = ((n_pos - 1) * pos_std**2 + (n_neg - 1) * neg_std**2) / (n_pos + n_neg - 2)
        pooled_std = np.sqrt(pooled_var)
        
        # Compute standardized score
        # This is similar to Cohen's d effect size
        epsilon = 1e-6
        sim_score = (pos_mean - neg_mean) / (pooled_std + epsilon)
        
        logger.info(
            f"  Score: {sim_score:.3f} (pos={pos_mean:.3f}, neg={neg_mean:.3f})"
        )
        
        return SimulationScore(
            layer=layer,
            head=head,
            sim_score=sim_score,
            pos_mean=pos_mean,
            neg_mean=neg_mean,
            pos_std=pos_std,
            neg_std=neg_std,
            n_positives=n_pos,
            n_negatives=n_neg
        )
    
    def simulate_batch(
        self,
        explanations: List[HeadExplanation]
    ) -> List[SimulationScore]:
        """
        Simulate multiple explanations.
        
        Args:
            explanations: List of HeadExplanation objects
            
        Returns:
            List of SimulationScore objects
        """
        scores = []
        
        logger.info(f"Simulating {len(explanations)} explanations...")
        
        for explanation in explanations:
            score = self.simulate_explanation(explanation)
            scores.append(score)
        
        logger.info(f"Completed simulation of {len(scores)} explanations")
        
        # Log statistics
        sim_scores = [s.sim_score for s in scores]
        logger.info(f"Mean sim_score: {np.mean(sim_scores):.3f}")
        logger.info(f"Median sim_score: {np.median(sim_scores):.3f}")
        logger.info(f"Max sim_score: {np.max(sim_scores):.3f}")
        
        return scores
    
    def save_scores(self, scores: List[SimulationScore], output_path: str):
        """Save scores to parquet file."""
        df = pd.DataFrame([s.to_dict() for s in scores])
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved {len(scores)} scores to {output_path}")


def load_scores(path: str) -> pd.DataFrame:
    """Load scores from parquet file."""
    df = pd.read_parquet(path)
    logger.info(f"Loaded {len(df)} scores from {path}")
    return df
