import ast
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor


# ============================================================
# CONFIG
# ============================================================

MODEL_ID = "showlab/ShowUI-2B"

OUTPUT_DIR = Path(
    r"D:\Kush\2nd Year\projects\IPD_models_testing\test_outputs"
)

SCREENSHOT_PATH = OUTPUT_DIR / "showui_test_screen.png"

MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1344 * 28 * 28

TARGETS = [
    "first chat in whatsapp",
    "unread chat message in whatsapp",
    "the minimize button",
]

SYSTEM_PROMPT = (
    "Based on the screenshot of the page, I give a text description "
    "and you give its corresponding location. "
    "The coordinate represents a clickable location [x, y] for an element, "
    "which is a relative coordinate on the screenshot, scaled from 0 to 1."
)


# ============================================================
# SCREENSHOT
# ============================================================

def capture_screen(output_path: Path):
    """
    Capture the complete Windows desktop.
    """

    import pyautogui

    screenshot = pyautogui.screenshot()
    screenshot = screenshot.convert("RGB")

    screenshot.save(output_path)

    print(f"Screenshot saved: {output_path}")
    print(f"Screenshot size: {screenshot.size}")

    return screenshot


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():
    print("=" * 70)
    print("Loading ShowUI-2B")
    print("=" * 70)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        device_map="cpu",
    )

    model.eval()

    print("Model loaded on CPU")
    print()

    return processor, model


# ============================================================
# PARSE SHOWUI OUTPUT
# ============================================================

def parse_coordinate(output_text: str):
    """
    Extract [x, y] from ShowUI output.
    """

    output_text = output_text.strip()

    print(f"Raw model output: {output_text}")

    # Direct parsing
    try:
        value = ast.literal_eval(output_text)

        if (
            isinstance(value, (list, tuple))
            and len(value) == 2
        ):
            return float(value[0]), float(value[1])

    except Exception:
        pass

    # Try to find a coordinate embedded in other text
    import re

    match = re.search(
        r"\[\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*\]",
        output_text,
    )

    if match:
        return float(match.group(1)), float(match.group(2))

    raise ValueError(
        f"Could not parse coordinate from model output:\n{output_text}"
    )


# ============================================================
# RUN GROUNDING
# ============================================================

def ground_target(
    processor,
    model,
    screenshot: Image.Image,
    target: str,
):
    """
    Run ShowUI in official UI-grounding mode.
    """

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": screenshot,
                },
                {
                    "type": "text",
                    "text": target,
                },
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # --------------------------------------------------------
    # Process image + text
    # --------------------------------------------------------

    inputs = processor(
        text=[text],
        images=[screenshot],
        padding=True,
        return_tensors="pt",
    )

    inputs = {
        key: value.to("cpu")
        for key, value in inputs.items()
    }

    # --------------------------------------------------------
    # Generate
    # --------------------------------------------------------

    start_time = time.time()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=128,
        )

    elapsed = time.time() - start_time

    # Remove prompt tokens
    generated_ids_trimmed = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(
            inputs["input_ids"],
            generated_ids,
        )
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    x, y = parse_coordinate(output_text)

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(
            f"Invalid normalized coordinate: [{x}, {y}]"
        )

    # --------------------------------------------------------
    # Convert normalized → pixels
    # --------------------------------------------------------

    width, height = screenshot.size

    pixel_x = round(x * width)
    pixel_y = round(y * height)

    return {
        "target": target,
        "normalized": (x, y),
        "pixel": (pixel_x, pixel_y),
        "raw_output": output_text,
        "time": elapsed,
    }


# ============================================================
# DRAW RESULT
# ============================================================

def draw_prediction(
    screenshot: Image.Image,
    result: dict,
    output_path: Path,
):
    """
    Draw ShowUI's predicted point onto the screenshot.
    """

    image = screenshot.copy()
    draw = ImageDraw.Draw(image)

    x, y = result["pixel"]
    nx, ny = result["normalized"]

    # --------------------------------------------------------
    # Crosshair
    # --------------------------------------------------------

    radius = 18

    draw.ellipse(
        [
            x - radius,
            y - radius,
            x + radius,
            y + radius,
        ],
        outline="red",
        width=5,
    )

    draw.line(
        [
            x - 30,
            y,
            x + 30,
            y,
        ],
        fill="red",
        width=4,
    )

    draw.line(
        [
            x,
            y - 30,
            x,
            y + 30,
        ],
        fill="red",
        width=4,
    )

    # --------------------------------------------------------
    # Label
    # --------------------------------------------------------

    label = (
        f"{result['target']}\n"
        f"normalized: [{nx:.3f}, {ny:.3f}]\n"
        f"pixel: ({x}, {y})"
    )

    try:
        font = ImageFont.truetype(
            "arial.ttf",
            22,
        )
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.multiline_textbbox(
        (0, 0),
        label,
        font=font,
    )

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    # Put label above the point when possible
    label_x = max(
        10,
        min(
            x - text_width // 2,
            image.width - text_width - 10,
        ),
    )

    label_y = max(
        10,
        y - text_height - 45,
    )

    # Background rectangle
    padding = 8

    draw.rectangle(
        [
            label_x - padding,
            label_y - padding,
            label_x + text_width + padding,
            label_y + text_height + padding,
        ],
        fill="black",
    )

    draw.multiline_text(
        (label_x, label_y),
        label,
        fill="white",
        font=font,
    )

    image.save(output_path)

    print(f"Annotated image saved: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 70)
    print("SHOWUI WINDOWS GROUNDING TEST")
    print("=" * 70)
    print()

    # --------------------------------------------------------
    # Capture screenshot
    # --------------------------------------------------------

    screenshot = capture_screen(
        SCREENSHOT_PATH
    )

    # --------------------------------------------------------
    # Load model once
    # --------------------------------------------------------

    processor, model = load_model()

    # --------------------------------------------------------
    # Test every target
    # --------------------------------------------------------

    results = []

    for index, target in enumerate(TARGETS, start=1):

        print()
        print("=" * 70)
        print(f"TEST {index}/{len(TARGETS)}")
        print("=" * 70)
        print(f"Target: {target}")
        print()

        try:

            result = ground_target(
                processor=processor,
                model=model,
                screenshot=screenshot,
                target=target,
            )

            results.append(result)

            print()
            print(f"Target:      {result['target']}")
            print(
                f"Normalized:  "
                f"[{result['normalized'][0]:.4f}, "
                f"{result['normalized'][1]:.4f}]"
            )
            print(
                f"Pixel:       "
                f"({result['pixel'][0]}, "
                f"{result['pixel'][1]})"
            )
            print(
                f"Inference:   "
                f"{result['time']:.2f} seconds"
            )

            # ------------------------------------------------
            # Save annotated screenshot
            # ------------------------------------------------

            safe_name = (
                target
                .replace("the ", "")
                .replace("Windows ", "")
                .replace(" ", "_")
            )

            output_path = (
                OUTPUT_DIR
                / f"showui_{safe_name}.png"
            )

            draw_prediction(
                screenshot=screenshot,
                result=result,
                output_path=output_path,
            )

        except Exception as e:

            print()
            print("ERROR")
            print(e)

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    for result in results:

        print()
        print(result["target"])

        print(
            f"  normalized = "
            f"[{result['normalized'][0]:.4f}, "
            f"{result['normalized'][1]:.4f}]"
        )

        print(
            f"  pixels     = "
            f"({result['pixel'][0]}, "
            f"{result['pixel'][1]})"
        )

        print(
            f"  inference  = "
            f"{result['time']:.2f}s"
        )

    print()
    print("=" * 70)
    print("NO UI ACTIONS WERE EXECUTED.")
    print("Only grounding predictions were generated.")
    print("=" * 70)


if __name__ == "__main__":
    main()  