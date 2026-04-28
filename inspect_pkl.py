import sys
sys.path.insert(0, "stylegan3")
import dnnlib
import legacy
import torch

def count_layers(model):
    return len(list(model.synthesis.named_modules()))

print("--- Anime Pickle (128) ---")
with dnnlib.util.open_url("models/sg3/stylegan3-anime-face-gen.pkl") as f:
    data = legacy.load_network_pkl(f)
    G = data["G_ema"]
    layers = [n for n, m in G.synthesis.named_modules() if hasattr(m, 'affine')]
    print(f"Synthesis layers with affine: {len(layers)}")
    # Print the last layer shape
    last_layer = layers[-1]
    for name, tensor in G.synthesis.named_parameters():
        if last_layer in name and "affine.weight" in name:
            print(f"Last layer ({last_layer}) shape: {tensor.shape}")

print("\n--- FFHQ Pickle (256) ---")
with dnnlib.util.open_url("models/sg3/stylegan3-t-ffhqu-256x256.pkl") as f:
    data = legacy.load_network_pkl(f)
    G = data["G_ema"]
    layers = [n for n, m in G.synthesis.named_modules() if hasattr(m, 'affine')]
    print(f"Synthesis layers with affine: {len(layers)}")
    last_layer = layers[-1]
    for name, tensor in G.synthesis.named_parameters():
        if last_layer in name and "affine.weight" in name:
            print(f"Last layer ({last_layer}) shape: {tensor.shape}")
