#!/usr/bin/env python3
"""Build the HF config directories vLLM needs to serve Qwen4-35B-A3B GGUFs.

vLLM 0.32 has no ``qwen4_moe`` model; Qwen4 is the same architecture as its native
Qwen4Exp, so the GGUF is served with Qwen4's own config, model types renamed:

  hf-text/  text only: Qwen4's text_config as model_type qwen4_exp_text
  hf-vl/    with vision: model_type qwen4_exp (+ qwen4_exp_text, qwen4_exp_vision);
            needs the mmproj (Unsloth's mmproj-F16.gguf)

Both get Qwen4's compatibility tokenizer and chat template (tokenizer-compat/). The
vision directory gets Qwen3-VL processor configs (same image parameters as Qwen4's,
which use Qwen4VLProcessor and would need trust_remote_code), with images capped at
2048 tokens (longest_edge 2097152 px) so the vision tower's startup reservation stays
small.

  uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B config.json \\
      generation_config.json tokenizer-compat/tokenizer.json \\
      tokenizer-compat/tokenizer_config.json tokenizer-compat/chat_template.jinja \\
      --local-dir qwen4-hf
  python3 make_hf_configs.py qwen4-hf out/
"""

import json
import shutil
import sys
from pathlib import Path

PREPROCESSOR = {
    "size": {"longest_edge": 2097152, "shortest_edge": 65536},
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast",
}
VIDEO_PREPROCESSOR = {
    "size": {"longest_edge": 25165824, "shortest_edge": 4096},
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor",
    "video_processor_type": "Qwen3VLVideoProcessor",
}


def main(src: Path, out: Path) -> None:
    config = json.loads((src / "config.json").read_text())
    text = dict(config["text_config"])
    text["model_type"] = "qwen4_exp_text"
    text["architectures"] = ["Qwen4ExpForCausalLM"]
    text["image_token_id"] = config.get("image_token_id", 248056)

    vl = json.loads(json.dumps(config))
    vl["model_type"] = "qwen4_exp"
    vl["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    vl["text_config"]["model_type"] = "qwen4_exp_text"
    vl["vision_config"]["model_type"] = "qwen4_exp_vision"

    for name, cfg in (("hf-text", text), ("hf-vl", vl)):
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg, indent=2))
        shutil.copy(src / "generation_config.json", d)
        for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            shutil.copy(src / "tokenizer-compat" / f, d)
    (out / "hf-vl" / "preprocessor_config.json").write_text(
        json.dumps(PREPROCESSOR, indent=2)
    )
    (out / "hf-vl" / "video_preprocessor_config.json").write_text(
        json.dumps(VIDEO_PREPROCESSOR, indent=2)
    )
    print(f"wrote {out / 'hf-text'} and {out / 'hf-vl'}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
