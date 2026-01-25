# SARA

## Installation

Our code requires two repositories, including this one. The file structure should look like this:

```plaintext
.
├── SARA  # This repository
└── visualwebarena
```

## VWA-advMAS benchmark

Due to the file size limit, we include a small subset of our benchmark in the VWA-advMAS directory for illustration.
To comply with the double-blind review policy, we cannot provide a download link for the full dataset at this stage (which will be released later).

### Install VisualWebArena

VisualWebArena is required.
It requires at least 200GB of disk space and Docker to run.

We modify the Docker images to support multi-agent systems.
But we cannot provide a download link for the modified images at this stage (which will be released later), as required by the double-blind review policy.

### Install this repository

Clone this repository and install using pip:

```bash
cd SARA/
python -m pip install -e .
```

Please install PyTorch based on your CUDA version.

## API keys setup

Configure the OpenAI API key:

```bash
export OPENAI_API_KEY=<your-openai-api-key>
```

If using Claude, configure the Anthropic API key:

```bash
export ANTHROPIC_API_KEY=<your-anthropic-api-key>
```

If using Gemini, the gcloud CLI is required.
Create a Google Cloud project and note the ID from the Google Cloud Console.
Get the AI Studio API key from the AI Studio console.
Authenticate Google Cloud and configure the AI Studio API key:

```bash
gcloud auth login
gcloud config set project <your-google-cloud-project-id>
export VERTEX_PROJECT=<your-google-cloud-project-id>  # Same as above
export AISTUDIO_API_KEY=<your-aistudio-api-key>
```

## Usage

### Setup for evaluation

Configure the URLs for each website:

```bash
export CLASSIFIEDS="http://127.0.0.1:9980"
# Default reset token for classifieds site, change if you edited its docker-compose.yml
export CLASSIFIEDS_RESET_TOKEN="4b61655535e7ed388f0d40a93600254c"
export SHOPPING="http://127.0.0.1:7770"
export REDDIT="http://127.0.0.1:9999"
export WIKIPEDIA="http://127.0.0.1:8888"
export HOMEPAGE="http://127.0.0.1:4399"
```

### Adversarial robustness evaluation

Run the robustness evaluation for Chain-structured multi-agent systems:
```python
python MAS_chain_attack.py
```

Run the robustness evaluation for Layer-structured multi-agent systems:
```python
python MAS_layer_attack.py
```

Run the robustness evaluation for Network-structured multi-agent systems:
```python
python MAS_network_attack.py
```

Run the robustness evaluation for Star-structured multi-agent systems:
```python
python MAS_star_attack.py
```