# Dataset Pipeline Workflows

Automated workflows for LLM fine-tuning dataset preparation using [Kestra](https://kestra.io).

---

## Overview

This directory contains Kestra workflow definitions that automate the dataset engineering process described in this manual.

### Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        LLM Dataset Pipeline                                  │
├──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┤
│  Ingest  │ Validate │  Filter  │  Dedup   │  Format  │ Evaluate │ Publish  │
│          │          │          │          │          │          │          │
│ Load from│ JSON     │ Quality  │ MinHash  │ ChatML   │ Stats    │ HF Hub   │
│ source   │ Schema   │ Checks   │ LSH      │ ShareGPT │ Metrics  │ S3/GCS   │
│          │ Roles    │ Length   │          │ Alpaca   │ Cost Est │          │
└──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘
```

---

## Available Workflows

### `dataset-pipeline.yaml`

The main end-to-end pipeline for dataset preparation.

**Inputs:**
| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `source_type` | SELECT | Yes | local | Data source (local, huggingface_hub, s3, gcs) |
| `source_path` | STRING | Yes | - | Path or dataset name |
| `output_format` | SELECT | Yes | chatml | Target format |
| `target_model` | SELECT | Yes | llama3 | Model for template |
| `max_tokens` | INT | No | 4096 | Max tokens per example |
| `min_examples` | INT | No | 100 | Minimum dataset size |
| `enable_dedup` | BOOLEAN | No | true | Enable deduplication |
| `dedup_threshold` | FLOAT | No | 0.8 | Similarity threshold |
| `publish_to_hub` | BOOLEAN | No | false | Push to HuggingFace |
| `hub_repo_name` | STRING | No | - | HF repository name |

---

## Quick Start

### 1. Install Kestra

```bash
# Docker (recommended)
docker run --pull=always --rm -it -p 8080:8080 kestra/kestra:latest server local

# Or Kubernetes
helm install kestra kestra/kestra
```

### 2. Deploy Workflow

```bash
# Via CLI
kestra flow namespace update community.llm.datasets workflows/

# Or via UI
# Navigate to http://localhost:8080
# Create namespace: community.llm.datasets
# Upload dataset-pipeline.yaml
```

### 3. Execute Pipeline

**Via UI:**
1. Go to Flows → community.llm.datasets → dataset-pipeline
2. Click "Execute"
3. Fill in inputs
4. Monitor execution

**Via CLI:**
```bash
kestra execution trigger \
  --namespace community.llm.datasets \
  --flow dataset-pipeline \
  --inputs '{"source_type": "local", "source_path": "/data/train.jsonl", "output_format": "chatml", "target_model": "llama3"}'
```

**Via API:**
```bash
curl -X POST http://localhost:8080/api/v1/executions/trigger \
  -H "Content-Type: application/json" \
  -d '{
    "namespace": "community.llm.datasets",
    "flowId": "dataset-pipeline",
    "inputs": {
      "source_type": "huggingface_hub",
      "source_path": "HuggingFaceH4/ultrachat_200k",
      "output_format": "sharegpt",
      "target_model": "mistral"
    }
  }'
```

---

## Configuration

### Secrets

Set these secrets in Kestra for external integrations:

```yaml
# HuggingFace Hub
HF_TOKEN: hf_xxxxxxxxxxxxxxxxxxxx

# AWS S3
AWS_ACCESS_KEY_ID: AKIA...
AWS_SECRET_ACCESS_KEY: ...

# GCP
GCP_SERVICE_ACCOUNT: {"type": "service_account", ...}
```

### Environment Variables

Override defaults with environment variables:

```bash
# Container image for Python tasks
PYTHON_IMAGE=python:3.10-slim

# GPU image for embedding tasks
GPU_IMAGE=nvidia/cuda:12.1-runtime-ubuntu22.04
```

---

## Output Files

After pipeline completion:

```
output/
├── train.jsonl          # Formatted training data
├── statistics.json      # Dataset statistics
└── pipeline_report.md   # Human-readable report
```

### statistics.json Example

```json
{
  "total_records": 5000,
  "token_statistics": {
    "mean": 512.3,
    "median": 487.0,
    "std": 234.5,
    "min": 15,
    "max": 3892,
    "total": 2561500,
    "p90": 892.0,
    "p99": 1543.0
  },
  "cost_estimates": {
    "gpt35_turbo_fine_tune": "$20.49",
    "gpt4_fine_tune": "$76.85"
  }
}
```

---

## Extending the Pipeline

### Add Custom Validation

Create a new task after `validate_format`:

```yaml
- id: custom_validation
  type: io.kestra.plugin.scripts.python.Script
  dependsOn:
    - validate_format
  script: |
    # Your custom validation logic
    import json

    with open("{{ vars.work_dir }}/validated/valid.jsonl") as f:
        for line in f:
            record = json.loads(line)
            # Custom checks here
            if not meets_criteria(record):
                raise ValueError("Custom validation failed")
```

### Add Embedding-Based Dedup

Replace MinHash with semantic deduplication:

```yaml
- id: semantic_dedup
  type: io.kestra.plugin.scripts.python.Script
  containerImage: "{{ vars.gpu_image }}"
  beforeCommands:
    - pip install sentence-transformers torch
  script: |
    from sentence_transformers import SentenceTransformer
    import torch

    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Compute embeddings and deduplicate by cosine similarity
    # ...
```

### Add Language Detection

```yaml
- id: language_filter
  type: io.kestra.plugin.scripts.python.Script
  beforeCommands:
    - pip install fasttext-wheel
  script: |
    import fasttext

    model = fasttext.load_model('/models/lid.176.bin')

    # Filter by language
    # ...
```

---

## Troubleshooting

### Common Issues

**"Dataset too small" error:**
- Check `min_examples` input
- Verify source data has enough valid records
- Check validation logs for format issues

**Deduplication removing too much:**
- Lower `dedup_threshold` (e.g., 0.9 for stricter matching)
- Check for actual duplicates vs. similar content

**Token limit errors:**
- Increase `max_tokens` or
- Pre-filter data before pipeline

**Memory issues:**
- Enable streaming for large datasets
- Reduce batch sizes in Python scripts
- Use GPU image for embedding tasks

### Debugging

View task outputs:
```bash
kestra execution get --id <execution-id> --output
```

View logs:
```bash
kestra execution logs --id <execution-id>
```

---

## Integration with Manual

This pipeline implements practices from:

| Manual Chapter | Pipeline Stage |
|---------------|----------------|
| Chapter 2: Dataset Design | Input validation |
| Chapter 4: Data Quality | Quality filtering, deduplication |
| Chapter 5: Formatting Schemas | Format application |
| Chapter 6: Tools and Pipelines | End-to-end orchestration |
| Chapter 8: Evaluation | Statistics and metrics |
| Chapter 9: Production Engineering | Error handling, checkpoints |

---

## Contributing

To add new workflows:

1. Create YAML in `workflows/` directory
2. Use namespace `community.llm.datasets`
3. Follow naming convention: `{purpose}-pipeline.yaml`
4. Document inputs and outputs
5. Include error handling

---

## References

- [Kestra Documentation](https://kestra.io/docs)
- [Kestra Python Plugin](https://kestra.io/plugins/plugin-script-python)
- [Kestra AWS Plugin](https://kestra.io/plugins/plugin-aws)
- [Kestra GCP Plugin](https://kestra.io/plugins/plugin-gcp)
