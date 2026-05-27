# vLLM Setup Guide

This repository is a custom fork of [vLLM v0.21.0](https://github.com/vllm-project/vllm/releases/tag/v0.21.0).

## 1. Environment Setup

Use a dedicated Conda environment to avoid dependency conflicts on the cluster.

First, load the required CUDA module based on the node of the cluster (Note: This environment was built using CUDA 12.1 on shuttle4.):

```bash
module load cuda/12.1

```

Create and activate the Conda environment using Python 3.10:

```bash
conda create -n vllm python=3.10 -y
conda activate vllm

```

## 2. Install PyTorch

Before building vLLM, install the exact PyTorch version (2.11.0) required for this build.

*For CUDA 12.1 or 12.4:*

```bash
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

```

## 3. Build vLLM from Source

Build the engine in editable mode (`-e`). Editable mode ensures that the custom latency logging scripts are actively linked to the environment.

```bash
pip install -e .

```

## 4. How to Run and Test vLLM

You do not need to download the model manually. vLLM will automatically fetch it from HuggingFace.

Start the vLLM API server in your terminal:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 32 \
  --enforce-eager

```

### Verifying the Endpoint

Open a second terminal, activate your Conda environment, and ensure you have the OpenAI python client installed (`pip install openai`). Save the following code as `test.py` and run it (`python test.py`) to verify the engine is responding and tracking latency:

```python
# test.py
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

response = client.chat.completions.create(
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    messages=[
        {"role": "user", "content": "Explain the importance of low latency in AI in one paragraph."}
    ]
)

print(response.choices[0].message.content)

```
