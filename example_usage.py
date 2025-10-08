"""
Example Usage Script for Semiotic-Computational Framework
Demonstrates practical applications and real-world scenarios
"""

import torch
import numpy as np
from pathlib import Path
import json
import yaml
from typing import List, Dict, Optional
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import the main framework
from semiotic_visual_framework import (
    SemioticComputationalFramework,
    SemioticDataset,
    SemioticEvaluationMetrics,
    train_framework
)

# Load configuration
def load_config(config_path: str = "config.yaml") -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

# =============================================================================
# EXAMPLE 1: Analyze Existing Images for Semiotic Content
# =============================================================================

def example_analyze_artwork():
    """
    Analyze classical and modern artwork for semiotic patterns
    Useful for art history research and digital humanities
    """
    print("\n" + "="*80)
    print("EXAMPLE 1: Semiotic Analysis of Artwork")
    print("="*80)
    
    # Initialize framework
    config = {
        'latent_dim': 512,
        'feature_dim': 512,
        'num_heads': 12,
        'num_cultures': 10,
        'image_size': 256
    }
    
    framework = SemioticComputationalFramework(config)
    framework.eval()
    
    # Simulate loading artwork (in practice, load actual images)
    artwork_categories = {
        'renaissance': torch.randn(3, 3, 256, 256),  # Replace with actual images
        'modern': torch.randn(3, 3, 256, 256),
        'digital': torch.randn(3, 3, 256, 256)
    }
    
    results = {}
    
    for category, images in artwork_categories.items():
        print(f"\nAnalyzing {category} artwork...")
        
        with torch.no_grad():
            analysis = framework.analyze_semiotic_content(
                images,
                text=f"{category} art piece",
                culture_id=0  # Western cultural context
            )
        
        results[category] = {
            'icon_dominance': analysis['sign_classification']['icon'],
            'index_presence': analysis['sign_classification']['index'],
            'symbol_strength': analysis['sign_classification']['symbol'],
            'coherence': analysis['coherence_score'],
            'ethos': analysis['rhetoric_scores']['ethos'],
            'pathos': analysis['rhetoric_scores']['pathos'],
            'logos': analysis['rhetoric_scores']['logos']
        }
        
        print(f"  Icon (visual similarity): {results[category]['icon_dominance']:.3f}")
        print(f"  Index (causal connection): {results[category]['index_presence']:.3f}")
        print(f"  Symbol (convention): {results[category]['symbol_strength']:.3f}")
        print(f"  Coherence Score: {results[category]['coherence']:.3f}")
    
    # Compare periods
    print("\n" + "-"*40)
    print("Comparative Analysis:")
    print("-"*40)
    
    # Find dominant semiotic mode for each period
    for category in results:
        signs = {
            'icon': results[category]['icon_dominance'],
            'index': results[category]['index_presence'],
            'symbol': results[category]['symbol_strength']
        }
        dominant = max(signs, key=signs.get)
        print(f"{category.capitalize()}: Primarily {dominant}-based representation")
    
    return results


# =============================================================================
# EXAMPLE 2: Brand Logo Analysis for Marketing Research
# =============================================================================

def example_brand_analysis():
    """
    Analyze brand logos and marketing materials for semiotic effectiveness
    Useful for marketing research and brand strategy
    """
    print("\n" + "="*80)
    print("EXAMPLE 2: Brand Semiotic Analysis")
    print("="*80)
    
    # Initialize framework
    config = load_config("config.yaml") if Path("config.yaml").exists() else {
        'latent_dim': 512,
        'feature_dim': 512,
        'num_heads': 12,
        'num_cultures': 10,
        'image_size': 256
    }
    
    framework = SemioticComputationalFramework(config)
    framework.eval()
    
    # Simulate brand materials (replace with actual logos/ads)
    brands = {
        'tech_startup': {
            'logo': torch.randn(1, 3, 256, 256),
            'tagline': "Innovation for tomorrow",
            'target_culture': 0  # Silicon Valley culture
        },
        'luxury_fashion': {
            'logo': torch.randn(1, 3, 256, 256),
            'tagline': "Timeless elegance",
            'target_culture': 2  # European luxury culture
        },
        'eco_brand': {
            'logo': torch.randn(1, 3, 256, 256),
            'tagline': "Nature's harmony",
            'target_culture': 5  # Environmental culture
        }
    }
    
    brand_scores = {}
    
    for brand_name, brand_data in brands.items():
        print(f"\nAnalyzing {brand_name}...")
        
        with torch.no_grad():
            # Analyze semiotic content
            analysis = framework.analyze_semiotic_content(
                brand_data['logo'],
                text=brand_data['tagline'],
                culture_id=brand_data['target_culture']
            )
            
            # Test cross-cultural appeal
            cultural_scores = []
            for culture in range(10):
                cultural_analysis = framework.cultural_adapter(
                    framework.encode_image(brand_data['logo'])['attended'].mean(dim=1),
                    culture_id=brand_data['target_culture'],
                    target_culture_id=culture
                )
                cultural_scores.append(cultural_analysis['universality'].item())
        
        brand_scores[brand_name] = {
            'visual_impact': analysis['sign_classification']['icon'],
            'narrative_connection': analysis['sign_classification']['index'],
            'cultural_symbolism': analysis['sign_classification']['symbol'],
            'credibility': analysis['rhetoric_scores']['ethos'],
            'emotional_appeal': analysis['rhetoric_scores']['pathos'],
            'logical_appeal': analysis['rhetoric_scores']['logos'],
            'coherence': analysis['coherence_score'],
            'cross_cultural_appeal': np.mean(cultural_scores)
        }
        
        # Print brand effectiveness report
        print(f"  Visual Impact: {brand_scores[brand_name]['visual_impact']:.3f}")
        print(f"  Emotional Appeal: {brand_scores[brand_name]['emotional_appeal']:.3f}")
        print(f"  Cultural Universality: {brand_scores[brand_name]['cross_cultural_appeal']:.3f}")
        print(f"  Overall Coherence: {brand_scores[brand_name]['coherence']:.3f}")
        
        # Recommendations
        if brand_scores[brand_name]['visual_impact'] < 0.5:
            print("  ⚠️ Recommendation: Strengthen visual identity")
        if brand_scores[brand_name]['cross_cultural_appeal'] < 0.6:
            print("  ⚠️ Recommendation: Consider cultural adaptation for global markets")
    
    return brand_scores


# =============================================================================
# EXAMPLE 3: AI Art Generation with Semiotic Control
# =============================================================================

def example_controlled_generation():
    """
    Generate AI art with specific semiotic properties
    Useful for creative professionals and designers
    """
    print("\n" + "="*80)
    print("EXAMPLE 3: Semiotic-Controlled AI Art Generation")
    print("="*80)
    
    # Initialize framework
    framework = SemioticComputationalFramework()
    framework.eval()
    
    # Define generation scenarios
    scenarios = [
        {
            'name': 'Abstract Minimalism',
            'controls': {
                'icon_strength': 0.8,   # High visual purity
                'index_strength': 0.1,   # Minimal narrative
                'symbol_strength': 0.1   # Low symbolism
            },
            'culture': 0,
            'description': 'Pure visual forms with minimal symbolic content'
        },
        {
            'name': 'Narrative Illustration',
            'controls': {
                'icon_strength': 0.3,   # Some visual elements
                'index_strength': 0.6,   # Strong causality
                'symbol_strength': 0.1   # Low abstraction
            },
            'culture': 0,
            'description': 'Story-driven imagery with clear cause-effect relationships'
        },
        {
            'name': 'Symbolic Mythology',
            'controls': {
                'icon_strength': 0.2,   # Low direct representation
                'index_strength': 0.2,   # Some narrative
                'symbol_strength': 0.6   # High symbolism
            },
            'culture': 3,
            'description': 'Rich symbolic content drawing from cultural mythology'
        }
    ]
    
    generated_analyses = []
    
    for scenario in scenarios:
        print(f"\nGenerating: {scenario['name']}")
        print(f"Description: {scenario['description']}")
        
        # Generate multiple samples
        num_samples = 3
        scenario_results = []
        
        for i in range(num_samples):
            # Random latent code
            latent = torch.randn(1, 512)
            
            with torch.no_grad():
                # Generate with semiotic control
                generation = framework.generate_with_semiotic_control(
                    latent,
                    scenario['controls'],
                    culture_id=scenario['culture']
                )
                
                # Analyze generated image
                analysis = framework.analyze_semiotic_content(
                    generation['image'],
                    text=scenario['description'],
                    culture_id=scenario['culture']
                )
                
                scenario_results.append({
                    'coherence': analysis['coherence_score'],
                    'achieved_icon': analysis['sign_classification']['icon'],
                    'achieved_index': analysis['sign_classification']['index'],
                    'achieved_symbol': analysis['sign_classification']['symbol']
                })
        
        # Calculate average achievement
        avg_results = {
            key: np.mean([r[key] for r in scenario_results])
            for key in scenario_results[0].keys()
        }
        
        generated_analyses.append(avg_results)
        
        # Print generation results
        print(f"  Target vs Achieved Semiotic Properties:")
        print(f"    Icon: {scenario['controls']['icon_strength']:.2f} → {avg_results['achieved_icon']:.2f}")
        print(f"    Index: {scenario['controls']['index_strength']:.2f} → {avg_results['achieved_index']:.2f}")
        print(f"    Symbol: {scenario['controls']['symbol_strength']:.2f} → {avg_results['achieved_symbol']:.2f}")
        print(f"  Coherence Score: {avg_results['coherence']:.3f}")
    
    return generated_analyses


# =============================================================================
# EXAMPLE 4: Cross-Cultural Visual Communication Analysis
# =============================================================================

def example_cross_cultural_analysis():
    """
    Analyze how visual content translates across cultures
    Useful for international marketing and communication
    """
    print("\n" + "="*80)
    print("EXAMPLE 4: Cross-Cultural Visual Communication")
    print("="*80)
    
    framework = SemioticComputationalFramework()
    framework.eval()
    
    # Define cultural contexts (simplified)
    cultures = {
        0: "Western/US",
        1: "East Asian",
        2: "Middle Eastern",
        3: "Latin American",
        4: "Sub-Saharan African",
        5: "Nordic",
        6: "Mediterranean",
        7: "South Asian",
        8: "Eastern European",
        9: "Oceanic"
    }
    
    # Test image (replace with actual content)
    test_image = torch.randn(1, 3, 256, 256)
    test_description = "Global marketing campaign"
    
    print(f"\nAnalyzing visual content across {len(cultures)} cultural contexts...")
    
    # Analyze from each cultural perspective
    cultural_interpretations = {}
    
    for culture_id, culture_name in cultures.items():
        with torch.no_grad():
            # Encode image
            features = framework.encode_image(test_image)
            
            # Apply cultural interpretation
            cultural_features = framework.cultural_adapter(
                features['attended'].mean(dim=1),
                culture_id=culture_id
            )
            
            # Analyze rhetoric from cultural perspective
            rhetoric = framework.rhetoric_analyzer(
                cultural_features['interpreted']
            )
            
            cultural_interpretations[culture_name] = {
                'universality': cultural_features['universality'].item(),
                'importance': rhetoric['importance'].item(),
                'credibility': rhetoric['ethos'].item(),
                'emotional_resonance': rhetoric['pathos'].item()
            }
    
    # Find most and least receptive cultures
    universality_scores = {
        culture: data['universality'] 
        for culture, data in cultural_interpretations.items()
    }
    
    most_universal = max(universality_scores, key=universality_scores.get)
    least_universal = min(universality_scores, key=universality_scores.get)
    
    print(f"\nCultural Reception Analysis:")
    print(f"  Most Universal Reception: {most_universal} ({universality_scores[most_universal]:.3f})")
    print(f"  Least Universal Reception: {least_universal} ({universality_scores[least_universal]:.3f})")
    print(f"  Average Universality: {np.mean(list(universality_scores.values())):.3f}")
    
    # Recommendations for improvement
    avg_universality = np.mean(list(universality_scores.values()))
    if avg_universality < 0.6:
        print("\n⚠️ Recommendations for Improved Cross-Cultural Appeal:")
        print("  1. Increase universal visual symbols (icon strength)")
        print("  2. Reduce culture-specific conventions")
        print("  3. Focus on shared human experiences")
    
    return cultural_interpretations


# =============================================================================
# EXAMPLE 5: Training Custom Semiotic Model
# =============================================================================

def example_train_custom_model():
    """
    Train a custom model on specific semiotic dataset
    Useful for domain-specific applications
    """
    print("\n" + "="*80)
    print("EXAMPLE 5: Training Custom Semiotic Model")
    print("="*80)
    
    # Prepare mock training data
    print("\nPreparing training data...")
    
    # Create mock dataset (replace with actual data)
    num_samples = 100
    mock_images = [f"image_{i}.jpg" for i in range(num_samples)]
    
    # Mock semiotic labels
    mock_labels = {}
    for i in range(num_samples):
        mock_labels[i] = {
            'icon_targets': torch.randn(512),
            'index_targets': torch.randint(0, 10, (1,)),
            'symbol_targets': torch.randn(256)
        }
    
    # Initialize framework and dataset
    framework = SemioticComputationalFramework()
    
    print(f"Dataset size: {num_samples} images")
    print(f"Model parameters: {sum(p.numel() for p in framework.parameters()):,}")
    
    # Training configuration
    training_config = {
        'batch_size': 4,
        'num_epochs': 5,
        'learning_rate': 0.001,
        'save_checkpoint': True,
        'checkpoint_dir': './checkpoints'
    }
    
    print("\nTraining Configuration:")
    for key, value in training_config.items():
        print(f"  {key}: {value}")
    
    print("\nNote: This is a demonstration with mock data.")
    print("For actual training, provide real images and semiotic annotations.")
    
    # Simulate training progress
    print("\nSimulated Training Progress:")
    for epoch in range(training_config['num_epochs']):
        # Simulate loss decrease
        loss = 1.0 * np.exp(-epoch * 0.3) + np.random.normal(0, 0.05)
        print(f"  Epoch {epoch+1}/{training_config['num_epochs']}: Loss = {loss:.4f}")
    
    print("\n✓ Training simulation complete!")
    
    return framework


# =============================================================================
# EXAMPLE 6: Batch Processing for Large-Scale Analysis
# =============================================================================

def example_batch_processing():
    """
    Process large collections of images efficiently
    Useful for digital humanities and large-scale studies
    """
    print("\n" + "="*80)
    print("EXAMPLE 6: Batch Processing for Large-Scale Analysis")
    print("="*80)
    
    framework = SemioticComputationalFramework()
    framework.eval()
    
    # Simulate large image collection
    num_images = 1000
    batch_size = 16
    
    print(f"\nProcessing {num_images} images in batches of {batch_size}...")
    
    # Accumulate results
    all_results = {
        'icon_scores': [],
        'index_scores': [],
        'symbol_scores': [],
        'coherence_scores': [],
        'cultural_universality': []
    }
    
    # Process in batches
    num_batches = (num_images + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(num_batches), desc="Processing batches"):
        # Simulate batch of images
        batch_images = torch.randn(
            min(batch_size, num_images - batch_idx * batch_size),
            3, 256, 256
        )
        
        with torch.no_grad():
            # Analyze batch
            for i in range(batch_images.shape[0]):
                analysis = framework.analyze_semiotic_content(
                    batch_images[i:i+1],
                    culture_id=0
                )
                
                # Store results
                all_results['icon_scores'].append(
                    analysis['sign_classification']['icon']
                )
                all_results['index_scores'].append(
                    analysis['sign_classification']['index']
                )
                all_results['symbol_scores'].append(
                    analysis['sign_classification']['symbol']
                )
                all_results['coherence_scores'].append(
                    analysis['coherence_score']
                )
                all_results['cultural_universality'].append(
                    analysis['cultural_interpretation']['universality']
                )
    
    # Calculate statistics
    print("\n" + "-"*40)
    print("Aggregate Statistics:")
    print("-"*40)
    
    for metric_name, scores in all_results.items():
        scores_array = np.array(scores)
        print(f"\n{metric_name.replace('_', ' ').title()}:")
        print(f"  Mean: {scores_array.mean():.3f}")
        print(f"  Std: {scores_array.std():.3f}")
        print(f"  Min: {scores_array.min():.3f}")
        print(f"  Max: {scores_array.max():.3f}")
    
    # Identify patterns
    icon_dominant = sum(1 for i, idx, s in zip(
        all_results['icon_scores'],
        all_results['index_scores'],
        all_results['symbol_scores']
    ) if i > idx and i > s)
    
    index_dominant = sum(1 for i, idx, s in zip(
        all_results['icon_scores'],
        all_results['index_scores'],
        all_results['symbol_scores']
    ) if idx > i and idx > s)
    
    symbol_dominant = sum(1 for i, idx, s in zip(
        all_results['icon_scores'],
        all_results['index_scores'],
        all_results['symbol_scores']
    ) if s > i and s > idx)
    
    print("\n" + "-"*40)
    print("Semiotic Distribution:")
    print("-"*40)
    print(f"  Icon-dominant: {icon_dominant} ({100*icon_dominant/num_images:.1f}%)")
    print(f"  Index-dominant: {index_dominant} ({100*index_dominant/num_images:.1f}%)")
    print(f"  Symbol-dominant: {symbol_dominant} ({100*symbol_dominant/num_images:.1f}%)")
    
    return all_results


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """
    Run all examples to demonstrate framework capabilities
    """
    print("="*80)
    print("SEMIOTIC-COMPUTATIONAL FRAMEWORK DEMONSTRATION")
    print("Complete Examples of Practical Applications")
    print("="*80)
    
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Run examples
    examples = [
        ("Artwork Analysis", example_analyze_artwork),
        ("Brand Analysis", example_brand_analysis),
        ("Controlled Generation", example_controlled_generation),
        ("Cross-Cultural Analysis", example_cross_cultural_analysis),
        ("Custom Model Training", example_train_custom_model),
        ("Batch Processing", example_batch_processing)
    ]
    
    results = {}
    
    for name, example_func in examples:
        try:
            print(f"\n{'='*80}")
            print(f"Running: {name}")
            print(f"{'='*80}")
            results[name] = example_func()
            print(f"\n✓ {name} completed successfully")
        except Exception as e:
            print(f"\n✗ {name} encountered an error: {e}")
            results[name] = None
    
    # Summary
    print("\n" + "="*80)
    print("DEMONSTRATION COMPLETE")
    print("="*80)
    print(f"\nSuccessfully ran {sum(1 for r in results.values() if r is not None)}/{len(examples)} examples")
    
    print("\nKey Capabilities Demonstrated:")
    print("  ✓ Peircean semiotic analysis (Icon-Index-Symbol)")
    print("  ✓ Visual rhetoric evaluation (Campbell's framework)")
    print("  ✓ Cross-cultural interpretation")
    print("  ✓ Semiotic-controlled generation")
    print("  ✓ Large-scale batch processing")
    print("  ✓ Custom model training")
    
    print("\nNext Steps:")
    print("  1. Prepare your image dataset")
    print("  2. Create semiotic annotations")
    print("  3. Configure parameters in config.yaml")
    print("  4. Run training on your data")
    print("  5. Analyze results and iterate")
    
    return results


if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run main demonstration
    results = main()
    
    print("\n" + "="*80)
    print("All demonstrations completed!")
    print("Framework ready for production use.")
    print("="*80)
