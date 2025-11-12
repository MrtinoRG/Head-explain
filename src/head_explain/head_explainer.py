"""
OpenAI-based explanation generation for attention heads.

This module uses OpenAI's API to generate explanations for attention head behavior,
following the methodology from their neuron explainer work.

References:
- OpenAI's "Language models can explain neurons in language models"
  https://openai.com/index/language-models-can-explain-neurons-in-language-models/
- OpenAI automated-interpretability repository
  https://github.com/openai/automated-interpretability
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from jinja2 import Template

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
    logging.warning("OpenAI package not installed. Install with: pip install openai")

from .head_event_select import HeadEvent, deduplicate_events, compute_attention_statistics

logger = logging.getLogger(__name__)


@dataclass
class HeadExplanation:
    """
    Explanation for an attention head's behavior.
    
    Attributes:
        layer: Layer index
        head: Head index
        explanation: Natural language explanation of behavior
        positives: List of positive test strings
        negatives: List of negative test strings
        examples: Example events used for explanation
        stats: Attention pattern statistics
    """
    layer: int
    head: int
    explanation: str
    positives: List[str]
    negatives: List[str]
    examples: List[HeadEvent]
    stats: Dict[str, float]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'layer': self.layer,
            'head': self.head,
            'explanation': self.explanation,
            'positives': self.positives,
            'negatives': self.negatives,
            'n_examples': len(self.examples),
            'stats': self.stats,
        }


class HeadExplainer:
    """
    Generate explanations for attention head behavior using OpenAI's API.
    
    This follows OpenAI's explainer methodology: given examples of when a head
    activates and what it attends to, generate a falsifiable hypothesis about
    its behavior along with test cases.
    
    References:
        - OpenAI neuron explainer: https://github.com/openai/automated-interpretability
        - OpenAI API documentation: https://platform.openai.com/docs/
    """
    
    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.2,
        prompts_dir: Optional[str] = None
    ):
        """
        Initialize the explainer.
        
        Args:
            model_name: OpenAI model to use (e.g., "gpt-4o-mini")
            temperature: Sampling temperature
            prompts_dir: Directory containing prompt templates
        """
        if OpenAI is None:
            raise ImportError("OpenAI package required. Install with: pip install openai")
        
        self.client = OpenAI()
        self.model_name = model_name
        self.temperature = temperature
        
        # Load prompts
        if prompts_dir is None:
            prompts_dir = Path(__file__).parent.parent / "prompts"
        else:
            prompts_dir = Path(prompts_dir)
        
        self.system_prompt = self._load_prompt(prompts_dir / "head_explainer_system.txt")
        self.user_prompt_template = self._load_prompt(prompts_dir / "head_explainer_user.txt")
        
        logger.info(f"Initialized HeadExplainer with model {model_name}")
    
    def _load_prompt(self, path: Path) -> str:
        """Load a prompt template from file."""
        if not path.exists():
            raise FileNotFoundError(f"Prompt file not found: {path}")
        
        with open(path, 'r') as f:
            return f.read()
    
    def _prepare_examples_for_prompt(
        self,
        events: List[HeadEvent],
        max_examples: int = 8
    ) -> List[Dict]:
        """
        Prepare example events for the prompt.
        
        Args:
            events: List of HeadEvent objects
            max_examples: Maximum number of examples to include
            
        Returns:
            List of example dictionaries for prompt rendering
        """
        # Deduplicate to get diverse examples
        deduped = deduplicate_events(events, max_total=max_examples)
        
        prompt_examples = []
        
        for event in deduped:
            # Get top attended token
            if event.top_attended_tokens:
                top_token, top_pos, top_weight = event.top_attended_tokens[0]
                
                # Format other attended tokens
                other_attended = ", ".join([
                    f'"{tok}" (p={w:.2f})'
                    for tok, pos, w in event.top_attended_tokens[1:3]
                ])
            else:
                top_token = "N/A"
                top_pos = -1
                top_weight = 0.0
                other_attended = ""
            
            example = {
                'context_before': event.context_before[-50:] if event.context_before else '',
                'query_token': event.query_token,
                'context_after': event.context_after[:50] if event.context_after else '',
                'query_pos': event.position,
                'top_attended_token': top_token,
                'attended_pos': top_pos,
                'attention_weight': f"{top_weight:.2f}",
                'other_attended': other_attended
            }
            
            prompt_examples.append(example)
        
        return prompt_examples
    
    def generate_explanation(
        self,
        layer: int,
        head: int,
        events: List[HeadEvent],
        model_name: str = "gpt2"
    ) -> HeadExplanation:
        """
        Generate an explanation for an attention head.
        
        This uses OpenAI's API to analyze examples and generate:
        1. A concise explanation of the head's behavior
        2. Positive test cases that should trigger the behavior
        3. Negative test cases that should not trigger the behavior
        
        Args:
            layer: Layer index
            head: Head index
            events: List of HeadEvent objects showing when head activates
            model_name: Name of the transformer model being analyzed
            
        Returns:
            HeadExplanation object
            
        References:
            Adapted from OpenAI's neuron explainer methodology
            https://github.com/openai/automated-interpretability
        """
        logger.info(f"Generating explanation for layer {layer}, head {head}...")
        
        # Prepare examples and statistics
        prompt_examples = self._prepare_examples_for_prompt(events)
        stats = compute_attention_statistics(events)
        
        # Print prepared examples for inspection
        print("\n" + "="*80)
        print(f"PREPARED EXAMPLES FOR LAYER {layer}, HEAD {head}")
        print("="*80)
        print(f"Number of examples: {len(prompt_examples)}")
        print(f"Statistics: {json.dumps(stats, indent=2)}")
        print("\nExample entries:")
        for i, ex in enumerate(prompt_examples[:3], 1):  # Show first 3 examples
            print(f"\n--- Example {i} ---")
            print(f"Context before: ...{ex['context_before'][-30:]}")
            print(f"Query token: '{ex['query_token']}' (position {ex['query_pos']})")
            print(f"Context after: {ex['context_after'][:30]}...")
            print(f"Top attended: '{ex['top_attended_token']}' at pos {ex['attended_pos']} (weight: {ex['attention_weight']})")
            print(f"Other attended: {ex['other_attended']}")
        print("="*80 + "\n")
        
        # Render user prompt using Jinja2
        template = Template(self.user_prompt_template)
        user_prompt = template.render(
            model_name=model_name,
            layer=layer,
            head=head,
            n_examples=len(prompt_examples),
            examples=prompt_examples,
            stats=stats
        )
        
        # Print the full prompt being sent to the model
        print("\n" + "="*80)
        print(f"FULL PROMPT BEING SENT TO MODEL ({self.model_name})")
        print("="*80)
        print("\n--- SYSTEM MESSAGE ---")
        print(self.system_prompt)
        print("\n--- USER MESSAGE ---")
        print(user_prompt)
        print("="*80 + "\n")
        
        # Call OpenAI API
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"}
            )
            
            # Parse response
            content = response.choices[0].message.content
            
            # Print the model's response
            print("\n" + "="*80)
            print("MODEL RESPONSE")
            print("="*80)
            print(content)
            print("="*80 + "\n")
            
            result = json.loads(content)
            
            explanation = result.get('explanation', 'No explanation provided')
            positives = result.get('positives', [])
            negatives = result.get('negatives', [])
            
            logger.info(f"  Generated: {explanation[:100]}...")
            
        except Exception as e:
            logger.error(f"Error generating explanation: {e}")
            # Fallback
            explanation = f"Error generating explanation: {e}"
            positives = []
            negatives = []
        
        return HeadExplanation(
            layer=layer,
            head=head,
            explanation=explanation,
            positives=positives,
            negatives=negatives,
            examples=events[:10],  # Keep some examples for reference
            stats=stats
        )
    
    def generate_explanations_batch(
        self,
        events_by_head: Dict[tuple, List[HeadEvent]],
        model_name: str = "gpt2",
        max_heads: Optional[int] = None
    ) -> List[HeadExplanation]:
        """
        Generate explanations for multiple heads.
        
        Args:
            events_by_head: Dict mapping (layer, head) to list of events
            model_name: Name of transformer model being analyzed
            max_heads: Maximum number of heads to explain (None for all)
            
        Returns:
            List of HeadExplanation objects
        """
        explanations = []
        
        # Sort heads by total activation (sum of value norms)
        head_scores = []
        for (layer, head), events in events_by_head.items():
            total_activation = sum(e.value_norm for e in events)
            head_scores.append(((layer, head), total_activation))
        
        head_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Limit to max_heads
        if max_heads:
            head_scores = head_scores[:max_heads]
        
        logger.info(f"Generating explanations for {len(head_scores)} heads...")
        
        for (layer, head), _ in head_scores:
            events = events_by_head[(layer, head)]
            
            explanation = self.generate_explanation(
                layer=layer,
                head=head,
                events=events,
                model_name=model_name
            )
            
            explanations.append(explanation)
        
        logger.info(f"Generated {len(explanations)} explanations")
        
        return explanations
    
    def save_explanations(
        self,
        explanations: List[HeadExplanation],
        output_path: str
    ):
        """Save explanations to JSONL file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            for exp in explanations:
                f.write(json.dumps(exp.to_dict()) + '\n')
        
        logger.info(f"Saved {len(explanations)} explanations to {output_path}")


def load_explanations(path: str) -> List[Dict]:
    """Load explanations from JSONL file."""
    explanations = []
    
    with open(path, 'r') as f:
        for line in f:
            explanations.append(json.loads(line))
    
    logger.info(f"Loaded {len(explanations)} explanations from {path}")
    
    return explanations
