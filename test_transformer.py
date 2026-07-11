"""
Test script to verify the transformer model can initialize and run forward pass
"""
import torch
from src.transformer import DeepfakeDetector

def test_model():
    print("=" * 60)
    print("Testing DeepfakeDetector Model")
    print("=" * 60)
    
    try:
        # Initialize model
        print("\n✓ Initializing model...")
        model = DeepfakeDetector(
            sequence_length=10,
            embed_dim=1792
        )
        print("  Model initialized successfully!")
        
        # Check device compatibility
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n✓ Device: {device}")
        model = model.to(device)
        print("  Model moved to device successfully!")
        
        # Create dummy input
        print("\n✓ Creating dummy input...")
        batch_size = 2
        seq_len = 10
        channels = 3
        height = 380
        width = 380
        
        dummy_input = torch.randn(
            batch_size, seq_len, channels, height, width,
            device=device
        )
        print(f"  Input shape: {dummy_input.shape}")
        
        # Forward pass
        print("\n✓ Running forward pass...")
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
        
        # Check model parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n✓ Model Statistics:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        
        # Backward pass test
        print("\n✓ Testing backward pass...")
        model.train()
        output = model(dummy_input)
        loss = output.mean()
        loss.backward()
        print("  Backward pass successful!")
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS PASSED - Model is ready for training!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_model()
