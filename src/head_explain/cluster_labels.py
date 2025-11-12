"""
Clustering and canonical labeling for attention head explanations.

This module clusters similar explanations using HDBSCAN and sentence embeddings,
then generates canonical labels for each cluster using OpenAI's API.

References:
- HDBSCAN: https://hdbscan.readthedocs.io/
- Sentence Transformers: https://www.sbert.net/
"""

import json
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from collections import defaultdict

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None
    logging.warning("sentence-transformers not installed. Install with: pip install sentence-transformers")

try:
    import hdbscan
except ImportError:
    hdbscan = None
    logging.warning("hdbscan not installed. Install with: pip install hdbscan")

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from jinja2 import Template

logger = logging.getLogger(__name__)


@dataclass
class ExplanationCluster:
    """
    A cluster of similar attention head explanations.
    
    Attributes:
        cluster_id: Cluster identifier
        canonical_label: Short canonical description
        members: List of tuples containing (layer, head, explanation, positives, negatives)
        agreement: Mean cosine similarity to centroid
        specificity: Measure of how specific the label is
        coverage: Number of heads in cluster
    """
    cluster_id: int
    canonical_label: str
    members: List[tuple]
    agreement: float
    specificity: float
    coverage: int
    
    def to_dict(self) -> Dict:
        """Convert to dictionary, including sample examples from cluster members."""
        # Extract sample heads with their examples
        sample_data = []
        for item in self.members[:5]:  # Take up to 5 sample heads
            if len(item) >= 5:
                layer, head, explanation, positives, negatives = item[:5]
                sample_data.append({
                    'layer': layer,
                    'head': head,
                    'explanation': explanation,
                    'sample_positives': positives[:3] if positives else [],  # Include up to 3 positive examples
                    'sample_negatives': negatives[:3] if negatives else []   # Include up to 3 negative examples
                })
            else:
                # Fallback for old format without examples
                layer, head, explanation = item[:3]
                sample_data.append({
                    'layer': layer,
                    'head': head,
                    'explanation': explanation,
                    'sample_positives': [],
                    'sample_negatives': []
                })
        
        return {
            'cluster_id': self.cluster_id,
            'canonical_label': self.canonical_label,
            'n_members': len(self.members),
            'agreement': self.agreement,
            'specificity': self.specificity,
            'coverage': self.coverage,
            'sample_heads': [(item[0], item[1]) for item in self.members[:5]],  # Keep backward compatibility
            'examples': sample_data
        }


class ExplanationClusterer:
    """
    Cluster attention head explanations using HDBSCAN and sentence embeddings.
    
    This follows a robust clustering approach that can handle varying cluster
    densities and identifies noise/outliers.
    
    References:
        - HDBSCAN documentation: https://hdbscan.readthedocs.io/
        - Sentence-BERT: https://arxiv.org/abs/1908.10084
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        min_cluster_size: int = 3,
        min_samples: Optional[int] = None,
        openai_model: str = "gpt-4o-mini",
        prompts_dir: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize the clusterer.
        
        Args:
            embedding_model: SentenceTransformer model name or HuggingFace model ID
            min_cluster_size: Minimum cluster size for HDBSCAN (default: 3)
            min_samples: Minimum samples for HDBSCAN (None for auto)
            openai_model: OpenAI model for canonical labeling
            prompts_dir: Directory containing prompt templates
            device: Device to run embeddings on ('cuda', 'cpu', or specific device like 'cuda:0')
        """
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers required. Install with: pip install sentence-transformers")
        
        if hdbscan is None:
            raise ImportError("hdbscan required. Install with: pip install hdbscan")
        
        # Load embedding model
        logger.info(f"Loading embedding model: {embedding_model} on {device}...")
        try:
            self.embedding_model = SentenceTransformer(embedding_model, device=device)
            logger.info(f"Successfully loaded {embedding_model}")
        except Exception as e:
            logger.warning(f"Failed to load with device parameter: {e}")
            logger.info("Trying to load model and then move to device...")
            self.embedding_model = SentenceTransformer(embedding_model)
            self.embedding_model.to(device)
        
        # HDBSCAN parameters
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        
        # OpenAI for canonical labeling
        if OpenAI is not None:
            self.openai_client = OpenAI()
            self.openai_model = openai_model
        else:
            self.openai_client = None
            logger.warning("OpenAI not available for canonical labeling")
        
        # Load canonical labeler prompt
        if prompts_dir is None:
            prompts_dir = Path(__file__).parent.parent / "prompts"
        else:
            prompts_dir = Path(prompts_dir)
        
        with open(prompts_dir / "canonical_labeler.txt", 'r') as f:
            self.canonical_prompt_template = f.read()
        
        logger.info("Initialized ExplanationClusterer")
    
    def embed_explanations(
        self,
        explanations: List[Dict]
    ) -> np.ndarray:
        """
        Embed explanation texts using sentence-transformers.
        
        Args:
            explanations: List of explanation dicts with 'explanation' field
            
        Returns:
            Embedding matrix [n_explanations, embedding_dim]
        """
        texts = [exp['explanation'] for exp in explanations]
        
        logger.info(f"Embedding {len(texts)} explanations...")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            normalize_embeddings=True  # Normalize for cosine similarity
        )
        
        return embeddings
    
    def cluster_embeddings(
        self,
        embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Cluster embeddings using HDBSCAN with improved parameters.
        
        Uses euclidean metric on normalized embeddings (equivalent to cosine)
        and 'leaf' selection for more lenient clustering.
        
        Args:
            embeddings: Embedding matrix (should be normalized)
            
        Returns:
            Cluster labels (-1 for noise)
        """
        logger.info("Clustering with HDBSCAN...")
        
        # Ensure embeddings are normalized (for euclidean = cosine distance)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings_normalized = embeddings / (norms + 1e-8)
        
        # Use euclidean on normalized embeddings (equivalent to cosine distance)
        # Use 'leaf' selection which is more lenient than 'eom'
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric='euclidean',  # On normalized vectors = cosine distance
            cluster_selection_method='leaf',  # More lenient than 'eom'
            cluster_selection_epsilon=0.0,  # Allow all stable clusters
            prediction_data=True  # Enable soft clustering
        )
        
        labels = clusterer.fit_predict(embeddings_normalized)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = sum(labels == -1)
        
        logger.info(f"Found {n_clusters} clusters")
        logger.info(f"Noise points: {n_noise} ({n_noise/len(labels)*100:.1f}%)")
        
        # Log cluster sizes
        if n_clusters > 0:
            from collections import Counter
            cluster_sizes = Counter(labels)
            logger.info("Cluster sizes:")
            for cluster_id in sorted([c for c in cluster_sizes.keys() if c != -1]):
                logger.info(f"  Cluster {cluster_id}: {cluster_sizes[cluster_id]} members")
        
        return labels
    
    def compute_agreement(
        self,
        embeddings: np.ndarray,
        cluster_mask: np.ndarray
    ) -> float:
        """
        Compute agreement (mean cosine similarity to centroid).
        
        Args:
            embeddings: Embeddings for this cluster
            cluster_mask: Boolean mask for cluster members
            
        Returns:
            Mean cosine similarity to centroid
        """
        cluster_embeddings = embeddings[cluster_mask]
        
        if len(cluster_embeddings) == 0:
            return 0.0
        
        # Compute centroid
        centroid = cluster_embeddings.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        
        # Compute cosine similarities (embeddings are already normalized)
        similarities = cluster_embeddings @ centroid
        
        return float(similarities.mean())
    
    def compute_specificity(
        self,
        canonical_label: str
    ) -> float:
        """
        Compute specificity score for a label.
        
        Simple heuristic: unique content words / total words
        
        Args:
            canonical_label: The label text
            
        Returns:
            Specificity score
        """
        words = canonical_label.lower().split()
        
        if len(words) == 0:
            return 0.0
        
        # Filter out common stop words
        stop_words = {'the', 'a', 'an', 'to', 'of', 'and', 'or', 'in', 'on', 'at', 'for'}
        content_words = [w for w in words if w not in stop_words]
        
        # Unique content words
        unique_content = len(set(content_words))
        
        return unique_content / len(words)
    
    def generate_canonical_label(
        self,
        explanations: List[str],
        max_examples: int = 5
    ) -> str:
        """
        Generate canonical label for a cluster using OpenAI.
        
        Args:
            explanations: List of explanation strings
            max_examples: Maximum explanations to include in prompt
            
        Returns:
            Canonical label string
        """
        if self.openai_client is None:
            # Fallback: use most common words
            return "Cluster (no OpenAI)"
        
        # Sample explanations if too many
        if len(explanations) > max_examples:
            # Take the first few (could also sample randomly)
            explanations = explanations[:max_examples]
        
        # Render prompt
        template = Template(self.canonical_prompt_template)
        prompt = template.render(explanations=[{'explanation': e} for e in explanations])
        
        # Print the prompt being sent for canonical labeling
        print("\n" + "="*80)
        print("CANONICAL LABEL PROMPT")
        print("="*80)
        print(f"Model: {self.openai_model}")
        print(f"Number of explanations: {len(explanations)}")
        print("\nPrompt:")
        print(prompt)
        print("="*80 + "\n")
        
        try:
            response = self.openai_client.chat.completions.create(
                model=self.openai_model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=50
            )
            
            label = response.choices[0].message.content.strip()
            
            # Print the response
            print("\n" + "="*80)
            print("CANONICAL LABEL RESPONSE")
            print("="*80)
            print(f"Label: {label}")
            print("="*80 + "\n")
            
            # Remove quotes if present
            label = label.strip('"\'')
            
            return label
            
        except Exception as e:
            logger.error(f"Error generating canonical label: {e}")
            return "Cluster (error)"
    
    def cluster_explanations(
        self,
        explanations: List[Dict]
    ) -> List[ExplanationCluster]:
        """
        Cluster explanations and generate canonical labels.
        
        Uses a two-pass approach:
        1. Primary HDBSCAN clustering
        2. Secondary agglomerative clustering for unclustered items
        
        Args:
            explanations: List of explanation dicts with fields:
                         layer, head, explanation, etc.
            
        Returns:
            List of ExplanationCluster objects
        """
        if len(explanations) == 0:
            logger.warning("No explanations to cluster")
            return []
        
        # Embed
        embeddings = self.embed_explanations(explanations)
        
        # Primary clustering with HDBSCAN
        labels = self.cluster_embeddings(embeddings)
        
        # Secondary pass: try to cluster remaining noise points with agglomerative clustering
        noise_mask = labels == -1
        n_noise = noise_mask.sum()
        
        if n_noise > self.min_cluster_size:
            logger.info(f"Attempting secondary clustering on {n_noise} unclustered points...")
            
            try:
                from sklearn.cluster import AgglomerativeClustering
                
                # Use a distance threshold approach
                noise_embeddings = embeddings[noise_mask]
                
                # Tune threshold based on data size
                # Smaller threshold = stricter clustering
                distance_threshold = 0.25  # Cosine distance threshold
                
                secondary_clusterer = AgglomerativeClustering(
                    n_clusters=None,
                    distance_threshold=distance_threshold,
                    metric='cosine',
                    linkage='average'
                )
                
                secondary_labels = secondary_clusterer.fit_predict(noise_embeddings)
                
                # Get the max cluster ID from primary clustering
                max_primary_label = labels.max()
                
                # Filter secondary clusters by size
                from collections import Counter
                secondary_counts = Counter(secondary_labels)
                
                # Map secondary labels, filtering out small clusters
                new_label_map = {}
                next_cluster_id = max_primary_label + 1
                
                for sec_label, count in secondary_counts.items():
                    if count >= self.min_cluster_size:
                        new_label_map[sec_label] = next_cluster_id
                        next_cluster_id += 1
                    else:
                        new_label_map[sec_label] = -1  # Keep as noise
                
                # Update labels for noise points
                noise_indices = np.where(noise_mask)[0]
                for i, sec_label in enumerate(secondary_labels):
                    labels[noise_indices[i]] = new_label_map[sec_label]
                
                n_secondary_clusters = len([v for v in new_label_map.values() if v != -1])
                n_still_noise = sum(labels == -1)
                
                logger.info(f"Secondary clustering created {n_secondary_clusters} new clusters")
                logger.info(f"Remaining noise: {n_still_noise} ({n_still_noise/len(labels)*100:.1f}%)")
                
            except ImportError:
                logger.warning("scikit-learn not available for secondary clustering")
            except Exception as e:
                logger.warning(f"Secondary clustering failed: {e}")
        
        # Build clusters
        clusters_dict = defaultdict(list)
        for idx, label in enumerate(labels):
            if label != -1:  # Skip noise
                exp = explanations[idx]
                # Store layer, head, explanation, and examples (positives/negatives)
                clusters_dict[label].append((
                    exp['layer'],
                    exp['head'],
                    exp['explanation'],
                    exp.get('positives', []),
                    exp.get('negatives', [])
                ))
        
        # Create cluster objects
        clusters = []
        
        for cluster_id, members in clusters_dict.items():
            # Get embeddings for this cluster
            cluster_mask = labels == cluster_id
            
            # Compute agreement
            agreement = self.compute_agreement(embeddings, cluster_mask)
            
            # Generate canonical label
            # Extract just the explanation text (3rd element in tuple)
            member_explanations = [item[2] for item in members]
            canonical_label = self.generate_canonical_label(member_explanations)
            
            # Compute specificity
            specificity = self.compute_specificity(canonical_label)
            
            cluster = ExplanationCluster(
                cluster_id=int(cluster_id),
                canonical_label=canonical_label,
                members=members,
                agreement=agreement,
                specificity=specificity,
                coverage=len(members)
            )
            
            clusters.append(cluster)
        
        # Sort by coverage (largest first)
        clusters.sort(key=lambda c: c.coverage, reverse=True)
        
        logger.info(f"Created {len(clusters)} clusters total")
        logger.info(f"Total clustered heads: {sum(c.coverage for c in clusters)}/{len(explanations)}")
        
        return clusters
    
    def save_clusters(
        self,
        clusters: List[ExplanationCluster],
        output_path: str
    ):
        """Save clusters to JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'clusters': [c.to_dict() for c in clusters],
            'n_clusters': len(clusters),
            'total_heads': sum(c.coverage for c in clusters)
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved {len(clusters)} clusters to {output_path}")


def load_clusters(path: str) -> Dict:
    """Load clusters from JSON file."""
    with open(path, 'r') as f:
        data = json.load(f)
    
    logger.info(f"Loaded {data['n_clusters']} clusters from {path}")
    
    return data


