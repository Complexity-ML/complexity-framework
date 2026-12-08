"""~1B TR-HASH text profile over the same audited pretokenized corpus runner.

Shape follows the 200M profile's TR-HASH contract (4 query heads, 1 KV head,
4 experts top-2, shared SwiGLU) with hidden 1024 (head_dim 256, flash-attention
friendly) and 36 layers: ~0.98B total parameters, ~0.86B active per token.
All projection widths are multiples of 128 so NVFP4 GEMMs need no padding.

Example (4 GPUs, ~262k tokens/update):
    torchrun --standalone --nproc_per_node 4 -m complexity.training.text_pretraining_1b \\
        --tokenizer <tokenizer> \\
        --tokenized-data hf://datasets/AETHORIA-AI/data-32k-200b-tokens \\
        --tokenized-cache-gb 40 --num-workers 0 \\
        --precision nvfp4 --batch-size 4 --gradient-accumulation 16 --seq-len 1024 \\
        --target-tokens 3000000000 --warmup-tokens 150000000 --lr-scheduler wsd \\
        --save-steps 250 --resume auto --checkpoint-dir artifacts/tr_hash_1b
"""

from __future__ import annotations

from complexity.config import ModelConfig

from .text_pretraining import TRHash200MPretrainRunner


def make_1b_config() -> ModelConfig:
    return ModelConfig(
        hidden_size=1024,
        num_hidden_layers=36,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=2048,  # routed expert width = 2048 // 4 = 512
        shared_intermediate_size=5632,
        vocab_size=32000,
        max_position_embeddings=2048,
        attention_type="gqa",
        mlp_type="tr_hash_engine",
        num_experts=4,
        top_k=2,
        top_k_primary_weight=0.5,
        routing_strategy="token_id_composed_modulo",
        shared_expert=True,
        shared_output_scale=1.0,
        routed_output_scale=2.0,
        use_qk_norm=True,
        tie_word_embeddings=True,
    )


def build_1b_runner() -> TRHash200MPretrainRunner:
    return TRHash200MPretrainRunner(
        make_config=make_1b_config,
        run_name="tr-hash-1b",
        checkpoint_dir="artifacts/tr_hash_1b",
        default_lr=3e-4,
        default_batch_size=4,
        default_seq_len=1024,
        default_target_tokens=3_000_000_000,
        default_gradient_accumulation=16,
        default_gradient_checkpointing=False,
        # Fixed cadence: rotated checkpoints instead of 40 never-rotated token packs.
        default_save_steps=250,
        default_distributed_mode="ddp",
        optimizer_type="adamw",
        label_smoothing=0.0,
    )


def main():
    build_1b_runner().run()


if __name__ == "__main__":
    main()
