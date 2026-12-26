"""Convert a Whisper turbo checkpoint to MLX in half precision."""
import argparse
import json
from pathlib import Path

import mlx.core as mx

RENAME = [("model.", ""), (".layers.", ".blocks."),
          ("encoder_attn_layer_norm", "cross_attn_ln"),
          ("self_attn_layer_norm", "attn_ln"),
          ("final_layer_norm", "mlp_ln"),
          ("encoder_attn", "cross_attn"), ("self_attn", "attn"),
          ("q_proj", "query"), ("k_proj", "key"), ("v_proj", "value"),
          ("out_proj", "out"), ("fc1", "mlp1"), ("fc2", "mlp2"),
          ("encoder.layer_norm", "encoder.ln_post"),
          ("decoder.layer_norm", "decoder.ln"),
          ("embed_tokens", "token_embedding"),
          ("decoder.embed_positions.weight", "decoder.positional_embedding")]
CONFIG = {"n_mels": "num_mel_bins", "n_audio_ctx": "max_source_positions",
          "n_audio_state": "d_model",
          "n_audio_head": "encoder_attention_heads",
          "n_audio_layer": "encoder_layers", "n_vocab": "vocab_size",
          "n_text_ctx": "max_target_positions", "n_text_state": "d_model",
          "n_text_head": "decoder_attention_heads",
          "n_text_layer": "decoder_layers"}


def convert(path):
    weights = {}
    for name, value in mx.load(str(path)).items():
        # Tied output weights and fixed encoder positions
        if name in ("proj_out.weight",
                    "model.encoder.embed_positions.weight"):
            continue
        for old, new in RENAME:
            name = name.replace(old, new)
        if "conv" in name and value.ndim == 3:
            value = value.swapaxes(1, 2)
        weights[name] = value.astype(mx.float16)
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    weights = convert(args.model / "model.safetensors")
    # Decoder heads that word timestamps are read from
    generation = json.loads(
        (args.model / "generation_config.json").read_text())
    weights["alignment_heads"] = mx.array(generation["alignment_heads"])
    mx.save_safetensors(str(args.output / "weights.safetensors"), weights)
    config = json.loads((args.model / "config.json").read_text())
    (args.output / "config.json").write_text(json.dumps(
        {"model_type": "whisper",
         **{new: config[old] for new, old in CONFIG.items()}}, indent=1))
