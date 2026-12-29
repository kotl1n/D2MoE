from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download("meta-models/Muse-Glimmer-1.5-30B", local_dir="/marimo/moe/base")
hf_hub_download("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf",
                local_dir="/marimo/moe/lora")
