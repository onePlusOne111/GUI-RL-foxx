# conda create -n GUI-G1 python=3.11
# conda activate GUI-G1

# Qwen3-VL needs transformers>=4.57, so torch is pinned to a matching cu12.8 build.
pip install torch==2.8.0 torchvision==0.23.0

# nvcc is only needed so that the deepspeed sdist can generate its metadata.
conda install -y -c nvidia/label/cuda-12.8.1 cuda-nvcc cuda-cudart-dev
CUDA_HOME=$CONDA_PREFIX DS_BUILD_OPS=0 pip install --no-build-isolation deepspeed==0.17.6

# Install the packages in open-r1-multimodal .
cd src/open-r1-multimodal # We edit the grpo.py and grpo_trainer.py in open-r1 repo.
pip install -e ".[dev]"

# Addtional modules
pip install wandb==0.18.3
pip install tensorboardx
pip install qwen_vl_utils torchvision
# flash-attn has no prebuilt wheel for this torch/CUDA combination; training runs with
# `--attn_implementation sdpa` instead.
# pip install flash-attn --no-build-isolation
