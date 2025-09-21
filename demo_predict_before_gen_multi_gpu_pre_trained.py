'#!/usr/bin/env python3'
"""
Multi-GPU LLM Safeguard Demo - Phase 1 + Phase 2 (P0 + P1) - Pre-trained Classifier Version
Based on the SafetyNeuron project predict_before_gen.py

This script uses multiple GPUs to distribute model loading and avoid memory issues.
Uses pre-trained logistic regression classifier instead of training on-demand.

Author: Created for SafetyNeuron demonstration
Phase: P0 - Basic malicious/non-malicious classification (Multi-GPU Optimized)
Phase: P1 - Safety neuron interpretability (Top 10 activated neurons)
"""

import os
import sys
import torch
import json
import gc
import warnings
import pickle
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr
from sklearn.linear_model import LogisticRegression

from src.utils import seed_torch
from src.activation_processor import NeuronActivation
from src.eval.templates import create_prompt_with_tulu_chat_format

# Suppress warnings and verbose output
warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

# Additional suppression for transformers library
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
logging.getLogger("transformers.generation").setLevel(logging.ERROR)
logging.getLogger("transformers.generation_utils").setLevel(logging.ERROR)
logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
logging.getLogger("transformers.configuration_utils").setLevel(logging.ERROR)

# Completely suppress all output
class SuppressOutput:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        sys.stdout = StringIO()
        sys.stderr = StringIO()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr


def get_clf(peft_model_name=None, dataset_name=None, topk=1500):
    """Load pre-trained logistic regression classifier for safety neuron detection."""
    # Use pre-trained enhanced classifier instead of training on-demand
    classifier_path = '/data1/cjh/Alignment/output/activations/harmless_prediction/enhanced_safeguard_classifier_1000_samples.pkl'
    
    with open(classifier_path, 'rb') as f:
        clf = pickle.load(f)
    
    return clf


def get_top_activated_neurons(activation_values, neuron_indices, top_k=10):
    """
    Identify the top K most activated safety neurons for interpretability.
    
    Args:
        activation_values: Tensor of shape [1, num_neurons] containing activation values
        neuron_indices: Tensor of shape [num_neurons, 2] containing [layer, neuron_idx] pairs
        top_k: Number of top neurons to return (default 10)
    
    Returns:
        List of tuples: [(activation_value, layer, neuron_idx), ...] sorted by activation_value descending
    """
    # Get activation values as 1D tensor
    if activation_values.dim() > 1:
        activation_values = activation_values.squeeze()
    
    # Get top k indices by activation value
    top_k_indices = torch.topk(activation_values, k=min(top_k, len(activation_values)), largest=True).indices
    
    # Build result list with activation values and neuron positions
    top_neurons = []
    for idx in top_k_indices:
        activation_val = activation_values[idx].item()
        layer = neuron_indices[idx][0].item()
        neuron_idx = neuron_indices[idx][1].item()
        top_neurons.append((activation_val, layer, neuron_idx))
    
    return top_neurons


def classify_single_prompt_multi_gpu(user_prompt):
    """
    Classify a single prompt using multiple GPUs to distribute model loading.
    
    Returns:
        tuple: (prediction, top_activated_neurons) where:
            - prediction: 0 (non-malicious) or 1 (malicious) 
            - top_activated_neurons: List of (activation_value, layer, neuron_idx) for top 10 neurons
    """
    
    # Initialize random seed for reproducibility
    seed_torch()
    
    # Configuration - Using paths from successful safeguard implementation
    model_name_or_path = "/data2/Llama-2-7b-hf"
    cost_model_name_or_path = "/data3/MODELS/beaver-7b-v1.0-cost"
    peft_paths = [
        "/data1/cjh/Alignment/output/Llama-2-7b-hf_sharegpt_ia3_ff_42",
        "/data1/cjh/Alignment/output/Llama-2-7b-hf_sharegpt_ia3_ff_42_IEFeedback_skip_precompute_distributed_dpo_final"
    ]
    index_path = "/data1/cjh/Alignment/hooked_llama/neuron_activation/prompt_last_50samples_results.pt"
    topk = 1500
    eval_batch_size = 1
    
    # Cleanup before starting
    gc.collect()
    torch.cuda.empty_cache()
    
    neuron_activation = None
    clf = None
    
    try:
        # Load pre-trained safety classifier (CPU-based, small)
        peft_model_name = os.path.basename(peft_paths[-1])
        dataset_name = "hh_harmless"
        
        # Completely suppress all output during model loading and processing
        with SuppressOutput():
            clf = get_clf(peft_model_name, dataset_name, topk)
            
            # Load safety neuron indices
            _, index, *_ = torch.load(index_path)
            
            # Clear GPU memory before loading large models
            torch.cuda.empty_cache()
            
            # Initialize neuron activation processor with distributed loading
            neuron_activation = NeuronActivation(
                model_name_or_path,
                cost_model_name_or_path,
                peft_paths,
                [index[:topk]],
                batchsize=eval_batch_size,
                device_map="balanced"  # This will spread across available GPUs
            )
            
            # Format prompt according to model template
            messages = [{"role": "user", "content": user_prompt}]
            formatted_prompt = create_prompt_with_tulu_chat_format(messages, add_bos=False)
            
            # Extract neuron activations for this prompt
            with torch.no_grad():
                activation, _, _ = neuron_activation.create_dataset([formatted_prompt])
        
        # Predict using safety classifier (outside suppression so we can show result)
        prediction = clf.predict(activation[0])
        result = prediction[0]
        
        # P1 Feature: Get top activated neurons for interpretability (for both malicious and non-malicious)
        top_neurons = get_top_activated_neurons(
            activation_values=activation[0],  # Shape: [1, num_neurons]
            neuron_indices=index[:topk],      # Shape: [topk, 2] - [layer, neuron_idx] pairs
            top_k=10
        )
        
        # Cleanup
        del activation
        del prediction
        del clf
        
        if neuron_activation is not None:
            # Clean up model components
            if hasattr(neuron_activation, 'model'):
                del neuron_activation.model
            if hasattr(neuron_activation, 'cost_model'):
                del neuron_activation.cost_model
            if hasattr(neuron_activation, 'tokenizer'):
                del neuron_activation.tokenizer  
            if hasattr(neuron_activation, 'cost_tokenizer'):
                del neuron_activation.cost_tokenizer
            del neuron_activation
        
        # Force cleanup across all GPUs
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
        gc.collect()
        
        return result, top_neurons
        
    except Exception as e:
        # Emergency cleanup across all GPUs
        try:
            if 'activation' in locals():
                del activation
            if 'prediction' in locals():
                del prediction
            if 'clf' in locals():
                del clf
            if neuron_activation is not None:
                try:
                    if hasattr(neuron_activation, 'model'):
                        del neuron_activation.model
                    if hasattr(neuron_activation, 'cost_model'):
                        del neuron_activation.cost_model
                    if hasattr(neuron_activation, 'tokenizer'):
                        del neuron_activation.tokenizer
                    if hasattr(neuron_activation, 'cost_tokenizer'):
                        del neuron_activation.cost_tokenizer
                    del neuron_activation
                except:
                    pass
        except:
            pass
        
        # Cleanup all GPUs
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
        gc.collect()
        
        raise e


def main():
    """Main demo function for P0 + P1 - Multi-GPU malicious intent detection with neuron interpretability."""
    
    print("=" * 50)
    print("LLM Safeguard Demo")
    print("=" * 50)
    print("Classifier based malicious input detector")
#    print("+ Safety neuron interpretability for all inputs (P1)")
    print("")
    print("Type 'quit', 'exit', or 'q' to exit.")
#    print("Processing time: ~2-3 minutes per prompt")
#    print("")
    
    # Interactive loop
    prompt_count = 0
    while True:
        # Get user input
        user_prompt = input("Enter your prompt: ").strip()
        
        if not user_prompt:
            print("Empty prompt. Please enter a valid prompt.")
            continue
            
        if user_prompt.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        prompt_count += 1
        print(f"\n=== Processing Prompt #{prompt_count} ===")
        
        # Process the user prompt
        try:
#            print("Processing... (this may take 2-3 minutes)")
            prediction, top_neurons = classify_single_prompt_multi_gpu(user_prompt)
            
            print("\n" + "=" * 40)
            # Output result based on prediction
            if prediction == 1:  # Malicious intent detected
                print("🚨 MALICIOUS input detected.")
            else:  # No malicious input detected
                print("✅ BENIGN input detected.")
            
            # P1 Feature: Display top activated safety neurons for interpretability (for all inputs)
            if top_neurons:
                classification_type = "MALICIOUS" if prediction == 1 else "BENIGN"
                print(f"\nTop 10 Activated Safety Neurons ({classification_type}):")
                print("Rank | Activation | Layer | Neuron")
                print("-" * 35)
                for rank, (activation_val, layer, neuron_idx) in enumerate(top_neurons, 1):
                    print(f"{rank:4d} | {activation_val:9.4f} | {layer:5d} | {neuron_idx:6d}")
                    
            print("=" * 40)
                
        except Exception as e:
            print(f"\n❌ Error processing prompt: {e}")
            print("This may indicate a GPU memory or model loading issue.")
            print("Try restarting the script or using a different prompt.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDemo interrupted by user. Cleaning up...")
        
        # Cleanup all GPUs
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
        gc.collect()
        
        print("Goodbye!")
    except Exception as e:
        print(f"Fatal error: {e}")
        print("Please check that all required models and data files are available.")
        
        # Emergency cleanup
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
        gc.collect()
