import torch
import transformers
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

print("Torch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA:", torch.cuda.is_available())

print("\nLoading processor...")

processor = AutoProcessor.from_pretrained(
    "showlab/ShowUI-2B",
    min_pixels=256 * 28 * 28,
    max_pixels=1344 * 28 * 28,
)

print("Processor loaded successfully.")

print("\nLoading model...")

model = Qwen2VLForConditionalGeneration.from_pretrained(
    "showlab/ShowUI-2B",
    torch_dtype=torch.float32,
    device_map="cpu",
)

print("ShowUI loaded successfully.")
print("Device:", next(model.parameters()).device)