# Chapter 9: Production Engineering

**Error Handling, State Management, Concurrency, and Dependencies**

This chapter covers the engineering fundamentals that make dataset pipelines robust, scalable, and maintainable in production environments.

---

## Why This Chapter Matters

Dataset engineering in production differs from experimentation:

| Aspect | Experimentation | Production |
|--------|-----------------|------------|
| Scale | Hundreds of examples | Millions of examples |
| Reliability | "It worked once" | Must work every time |
| Recovery | Start over | Resume from checkpoint |
| Resources | Single machine | Distributed systems |
| Dependencies | "Whatever works" | Pinned, reproducible |

---

## Error Handling

### Pipeline Error Categories

```
Level 1: Data Errors
├── Format errors (malformed JSON, missing fields)
├── Encoding errors (UTF-8 issues, special characters)
├── Schema violations (wrong types, missing required fields)
└── Content errors (empty responses, truncated text)

Level 2: Processing Errors
├── Memory errors (OOM during processing)
├── Timeout errors (slow operations)
├── Network errors (downloading datasets)
└── Storage errors (disk full, permissions)

Level 3: Training Errors
├── Loss explosion (NaN/Inf values)
├── Gradient issues (vanishing/exploding)
├── Checkpoint failures (save/load errors)
└── Resource exhaustion (VRAM, RAM)
```

### Defensive Data Loading

Always validate before processing:

```python
import json
from typing import Optional, Dict, Any
from pathlib import Path

def safe_load_jsonl(
    file_path: str,
    required_fields: list[str] = None,
    on_error: str = "skip"  # "skip", "raise", "log"
) -> list[dict]:
    """Load JSONL with comprehensive error handling.

    Args:
        file_path: Path to JSONL file
        required_fields: Fields that must be present
        on_error: How to handle invalid lines

    Returns:
        List of valid records
    """
    valid_records = []
    errors = []

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)

                # Validate required fields
                if required_fields:
                    missing = [f for f in required_fields if f not in record]
                    if missing:
                        raise ValueError(f"Missing fields: {missing}")

                valid_records.append(record)

            except json.JSONDecodeError as e:
                error_info = {
                    "line": line_num,
                    "error": f"JSON decode error: {e}",
                    "content": line[:100]
                }
                errors.append(error_info)

                if on_error == "raise":
                    raise

            except ValueError as e:
                error_info = {
                    "line": line_num,
                    "error": str(e),
                    "content": line[:100]
                }
                errors.append(error_info)

                if on_error == "raise":
                    raise

    # Report errors
    if errors:
        print(f"Loaded {len(valid_records)} valid records")
        print(f"Skipped {len(errors)} invalid records")

        if on_error == "log":
            for err in errors[:10]:  # Show first 10
                print(f"  Line {err['line']}: {err['error']}")

    return valid_records


# Usage
data = safe_load_jsonl(
    "training_data.jsonl",
    required_fields=["messages"],
    on_error="log"
)
```

### Graceful Degradation Pattern

```python
def process_with_fallback(record: dict) -> Optional[dict]:
    """Process record with multiple fallback strategies."""

    # Strategy 1: Standard processing
    try:
        return standard_process(record)
    except KeyError as e:
        pass  # Try fallback

    # Strategy 2: Legacy format conversion
    try:
        converted = convert_legacy_format(record)
        return standard_process(converted)
    except Exception:
        pass

    # Strategy 3: Minimal extraction
    try:
        return extract_minimal_fields(record)
    except Exception:
        pass

    # All strategies failed
    return None


def standard_process(record):
    """Standard ChatML processing."""
    return {
        "messages": record["messages"]
    }


def convert_legacy_format(record):
    """Convert Alpaca to ChatML."""
    instruction = record.get("instruction", "")
    input_text = record.get("input", "")
    output = record.get("output", "")

    user_content = f"{instruction}\n{input_text}".strip() if input_text else instruction

    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": output}
        ]
    }


def extract_minimal_fields(record):
    """Last resort: extract any usable content."""
    # Find anything that looks like instruction/response
    for key in ["prompt", "question", "instruction", "input"]:
        if key in record:
            user_content = record[key]
            break
    else:
        raise ValueError("No input field found")

    for key in ["response", "answer", "output", "completion"]:
        if key in record:
            assistant_content = record[key]
            break
    else:
        raise ValueError("No output field found")

    return {
        "messages": [
            {"role": "user", "content": str(user_content)},
            {"role": "assistant", "content": str(assistant_content)}
        ]
    }
```

### Error Recovery During Training

```python
from transformers import TrainerCallback
import torch

class RobustTrainingCallback(TrainerCallback):
    """Handle training errors gracefully."""

    def __init__(self, max_nan_steps: int = 3):
        self.nan_count = 0
        self.max_nan_steps = max_nan_steps
        self.last_good_loss = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        loss = logs.get("loss")

        if loss is not None:
            # Check for NaN/Inf
            if torch.isnan(torch.tensor(loss)) or torch.isinf(torch.tensor(loss)):
                self.nan_count += 1
                print(f"WARNING: NaN/Inf loss detected ({self.nan_count}/{self.max_nan_steps})")

                if self.nan_count >= self.max_nan_steps:
                    print("ERROR: Too many NaN losses, stopping training")
                    control.should_training_stop = True
            else:
                self.nan_count = 0
                self.last_good_loss = loss

    def on_step_end(self, args, state, control, **kwargs):
        # Check for gradient explosion
        model = kwargs.get("model")
        if model is not None:
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5

            if total_norm > 1000:  # Threshold for concern
                print(f"WARNING: Large gradient norm: {total_norm:.2f}")
```

---

## State and Memory Management

### Why State Matters

Processing large datasets requires managing:
- **Progress state**: Where are we in the pipeline?
- **Intermediate results**: Processed data awaiting next stage
- **Checkpoints**: Recovery points for failures
- **Cache**: Avoid recomputing expensive operations

### Checkpoint-Based Processing

```python
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Any, Optional
from dataclasses import dataclass, asdict

@dataclass
class PipelineCheckpoint:
    """Track pipeline progress for recovery."""
    stage: str
    records_processed: int
    total_records: int
    last_record_id: Optional[str]
    timestamp: str
    metadata: dict

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> Optional['PipelineCheckpoint']:
        try:
            with open(path, 'r') as f:
                data = json.load(f)
                return cls(**data)
        except FileNotFoundError:
            return None


class CheckpointedProcessor:
    """Process datasets with checkpoint support."""

    def __init__(
        self,
        checkpoint_dir: str,
        checkpoint_interval: int = 1000
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_interval = checkpoint_interval

    def process_dataset(
        self,
        dataset: list[dict],
        processor_fn,
        stage_name: str
    ) -> list[dict]:
        """Process with automatic checkpointing."""

        checkpoint_path = self.checkpoint_dir / f"{stage_name}_checkpoint.json"
        output_path = self.checkpoint_dir / f"{stage_name}_output.jsonl"

        # Check for existing checkpoint
        checkpoint = PipelineCheckpoint.load(checkpoint_path)
        start_idx = 0
        results = []

        if checkpoint and checkpoint.stage == stage_name:
            print(f"Resuming from checkpoint: {checkpoint.records_processed} records")
            start_idx = checkpoint.records_processed

            # Load existing results
            if output_path.exists():
                with open(output_path, 'r') as f:
                    results = [json.loads(line) for line in f]

        # Process remaining records
        with open(output_path, 'a') as f:
            for i, record in enumerate(dataset[start_idx:], start=start_idx):
                try:
                    result = processor_fn(record)
                    if result is not None:
                        results.append(result)
                        f.write(json.dumps(result) + '\n')
                except Exception as e:
                    print(f"Error processing record {i}: {e}")
                    continue

                # Checkpoint periodically
                if (i + 1) % self.checkpoint_interval == 0:
                    checkpoint = PipelineCheckpoint(
                        stage=stage_name,
                        records_processed=i + 1,
                        total_records=len(dataset),
                        last_record_id=record.get("id"),
                        timestamp=datetime.now().isoformat(),
                        metadata={"output_file": str(output_path)}
                    )
                    checkpoint.save(checkpoint_path)
                    print(f"Checkpoint saved: {i + 1}/{len(dataset)}")

        # Final checkpoint
        checkpoint = PipelineCheckpoint(
            stage=stage_name,
            records_processed=len(dataset),
            total_records=len(dataset),
            last_record_id=None,
            timestamp=datetime.now().isoformat(),
            metadata={"status": "complete"}
        )
        checkpoint.save(checkpoint_path)

        return results


# Usage
processor = CheckpointedProcessor(
    checkpoint_dir="./pipeline_state",
    checkpoint_interval=500
)

# If this fails midway, you can re-run and it will resume
cleaned_data = processor.process_dataset(
    raw_data,
    processor_fn=clean_record,
    stage_name="cleaning"
)
```

### Memory-Efficient Processing

For datasets that don't fit in memory:

```python
from datasets import load_dataset

def process_large_dataset_streaming(
    dataset_name: str,
    output_path: str,
    process_fn,
    batch_size: int = 1000
):
    """Process large datasets without loading into memory."""

    # Stream from HuggingFace Hub
    dataset = load_dataset(dataset_name, split="train", streaming=True)

    batch = []
    total_processed = 0

    with open(output_path, 'w') as f:
        for record in dataset:
            batch.append(record)

            if len(batch) >= batch_size:
                # Process batch
                processed = [process_fn(r) for r in batch]
                processed = [p for p in processed if p is not None]

                # Write batch
                for p in processed:
                    f.write(json.dumps(p) + '\n')

                total_processed += len(processed)
                print(f"Processed: {total_processed}")

                batch = []

        # Process remaining
        if batch:
            processed = [process_fn(r) for r in batch]
            processed = [p for p in processed if p is not None]
            for p in processed:
                f.write(json.dumps(p) + '\n')
            total_processed += len(processed)

    print(f"Total processed: {total_processed}")
    return total_processed


# Usage for large datasets
process_large_dataset_streaming(
    "HuggingFaceFW/fineweb",
    "processed_fineweb.jsonl",
    process_fn=clean_and_format,
    batch_size=1000
)
```

### Caching Expensive Operations

```python
import hashlib
import pickle
from functools import wraps
from pathlib import Path

def cached_operation(cache_dir: str = ".cache"):
    """Cache decorator for expensive operations."""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create cache key from function name and arguments
            key_data = f"{func.__name__}:{str(args)}:{str(sorted(kwargs.items()))}"
            cache_key = hashlib.md5(key_data.encode()).hexdigest()

            cache_path = Path(cache_dir) / f"{cache_key}.pkl"
            cache_path.parent.mkdir(parents=True, exist_ok=True)

            # Check cache
            if cache_path.exists():
                print(f"Cache hit: {func.__name__}")
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)

            # Compute and cache
            result = func(*args, **kwargs)

            with open(cache_path, 'wb') as f:
                pickle.dump(result, f)

            return result

        return wrapper
    return decorator


# Usage
@cached_operation(cache_dir="./embedding_cache")
def compute_embeddings(texts: tuple, model_name: str) -> list:
    """Expensive embedding computation (cached)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return model.encode(list(texts))


# First call computes, subsequent calls use cache
embeddings = compute_embeddings(
    tuple(texts),  # Must be hashable
    model_name="all-MiniLM-L6-v2"
)
```

---

## Concurrency and Parallel Processing

### When to Parallelize

| Operation | Parallelizable? | Approach |
|-----------|-----------------|----------|
| Loading data | Yes | Multiple files in parallel |
| Format conversion | Yes | Multiprocessing |
| Embedding computation | Yes | Batched GPU |
| Deduplication | Partially | MapReduce pattern |
| Quality filtering | Yes | Multiprocessing |
| Training | Limited | Data parallel |

### Multiprocessing for CPU-Bound Tasks

```python
from multiprocessing import Pool, cpu_count
from functools import partial
import json

def process_chunk(records: list, processor_fn) -> list:
    """Process a chunk of records."""
    results = []
    for record in records:
        try:
            result = processor_fn(record)
            if result is not None:
                results.append(result)
        except Exception as e:
            continue
    return results


def parallel_process(
    data: list[dict],
    processor_fn,
    num_workers: int = None,
    chunk_size: int = 1000
) -> list[dict]:
    """Process dataset in parallel using multiprocessing."""

    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)

    # Split into chunks
    chunks = [
        data[i:i + chunk_size]
        for i in range(0, len(data), chunk_size)
    ]

    print(f"Processing {len(data)} records in {len(chunks)} chunks with {num_workers} workers")

    # Process in parallel
    with Pool(num_workers) as pool:
        process_with_fn = partial(process_chunk, processor_fn=processor_fn)
        chunk_results = pool.map(process_with_fn, chunks)

    # Flatten results
    results = []
    for chunk_result in chunk_results:
        results.extend(chunk_result)

    print(f"Processed: {len(results)} valid records")
    return results


# Usage
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")

def format_for_training(record: dict) -> dict:
    """Format and validate a single record."""
    messages = record.get("messages", [])

    # Apply chat template
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    # Validate length
    tokens = tokenizer.encode(formatted)
    if len(tokens) > 4096:
        return None

    return {"text": formatted, "token_count": len(tokens)}


# Process in parallel
formatted_data = parallel_process(
    raw_data,
    processor_fn=format_for_training,
    num_workers=8
)
```

### HuggingFace Datasets Parallelism

```python
from datasets import load_dataset

# Built-in multiprocessing with map()
dataset = load_dataset("json", data_files="data.jsonl", split="train")

def process_example(example):
    """Process single example."""
    # Your processing logic
    return {
        "text": example["text"].lower(),
        "length": len(example["text"])
    }

# Parallel processing with num_proc
processed = dataset.map(
    process_example,
    num_proc=8,  # Number of parallel processes
    desc="Processing"
)

# Batched processing for efficiency
def process_batch(batch):
    """Process batch of examples."""
    return {
        "text": [t.lower() for t in batch["text"]],
        "length": [len(t) for t in batch["text"]]
    }

processed = dataset.map(
    process_batch,
    batched=True,
    batch_size=1000,
    num_proc=8
)
```

### GPU Batching for Embeddings

```python
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def compute_embeddings_batched(
    texts: list[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    device: str = "cuda"
) -> torch.Tensor:
    """Compute embeddings with GPU batching."""

    model = SentenceTransformer(model_name, device=device)

    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Computing embeddings"):
        batch = texts[i:i + batch_size]

        with torch.no_grad():
            embeddings = model.encode(
                batch,
                convert_to_tensor=True,
                show_progress_bar=False
            )

        all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)


# Usage
texts = [record["text"] for record in data]
embeddings = compute_embeddings_batched(texts, batch_size=128)
```

### Async Operations for I/O-Bound Tasks

```python
import asyncio
import aiohttp
import aiofiles
from typing import Any

async def fetch_url(
    session: aiohttp.ClientSession,
    url: str,
    semaphore: asyncio.Semaphore
) -> dict:
    """Fetch single URL with rate limiting."""
    async with semaphore:
        try:
            async with session.get(url, timeout=30) as response:
                if response.status == 200:
                    return await response.json()
        except Exception as e:
            print(f"Error fetching {url}: {e}")
    return None


async def fetch_all_urls(
    urls: list[str],
    max_concurrent: int = 10
) -> list[dict]:
    """Fetch multiple URLs concurrently."""

    semaphore = asyncio.Semaphore(max_concurrent)

    async with aiohttp.ClientSession() as session:
        tasks = [
            fetch_url(session, url, semaphore)
            for url in urls
        ]
        results = await asyncio.gather(*tasks)

    return [r for r in results if r is not None]


# Usage
urls = ["https://api.example.com/data/1", "https://api.example.com/data/2"]
results = asyncio.run(fetch_all_urls(urls, max_concurrent=5))
```

---

## Dependency Management

### Why Dependencies Matter

Dataset pipelines depend on many libraries:
- **Version conflicts**: Different libraries need different versions
- **Reproducibility**: "It worked on my machine"
- **Security**: Outdated packages have vulnerabilities
- **Performance**: Wrong versions can be slower

### Environment Specification

Create a `requirements.txt` with pinned versions:

```text
# Core dataset processing
datasets==2.16.0
transformers==4.37.0
tokenizers==0.15.0

# Training
trl==0.7.6
peft==0.7.1
accelerate==0.25.0

# Unsloth (install separately)
# pip install unsloth

# Quality filtering
fasttext-wheel==0.9.2
datasketch==1.6.4
sentence-transformers==2.2.2

# Evaluation
rouge-score==0.1.2
evaluate==0.4.1
detoxify==0.5.1

# Utilities
torch==2.1.2
numpy==1.26.3
pandas==2.1.4
tqdm==4.66.1
```

### Conda Environment for Full Reproducibility

```yaml
# environment.yml
name: dataset-engineering
channels:
  - pytorch
  - nvidia
  - huggingface
  - conda-forge

dependencies:
  - python=3.10
  - pytorch=2.1.2
  - pytorch-cuda=12.1
  - pip
  - pip:
    - datasets==2.16.0
    - transformers==4.37.0
    - trl==0.7.6
    - peft==0.7.1
    - accelerate==0.25.0
    - sentence-transformers==2.2.2
    - fasttext-wheel==0.9.2
    - datasketch==1.6.4
```

Create environment:
```bash
conda env create -f environment.yml
conda activate dataset-engineering
```

### Docker for Complete Isolation

```dockerfile
# Dockerfile
FROM nvidia/cuda:12.1-devel-ubuntu22.04

# Install Python
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set Python
RUN ln -s /usr/bin/python3.10 /usr/bin/python

# Install dependencies
COPY requirements.txt /app/
WORKDIR /app
RUN pip install --no-cache-dir -r requirements.txt

# Copy code
COPY . /app

# Run
CMD ["python", "pipeline.py"]
```

### Dependency Validation

```python
import importlib.metadata
from packaging import version

def check_dependencies(requirements: dict[str, str]) -> bool:
    """Validate installed package versions."""

    all_ok = True

    for package, required_version in requirements.items():
        try:
            installed = importlib.metadata.version(package)

            # Parse version requirement
            if required_version.startswith(">="):
                min_ver = required_version[2:]
                if version.parse(installed) < version.parse(min_ver):
                    print(f"WARNING: {package} {installed} < {min_ver}")
                    all_ok = False
            elif required_version.startswith("=="):
                exact_ver = required_version[2:]
                if installed != exact_ver:
                    print(f"WARNING: {package} {installed} != {exact_ver}")
                    all_ok = False
            else:
                if installed != required_version:
                    print(f"INFO: {package} {installed} (expected {required_version})")

        except importlib.metadata.PackageNotFoundError:
            print(f"ERROR: {package} not installed")
            all_ok = False

    return all_ok


# Usage at pipeline start
REQUIRED = {
    "datasets": ">=2.16.0",
    "transformers": ">=4.37.0",
    "torch": ">=2.0.0",
}

if not check_dependencies(REQUIRED):
    print("WARNING: Some dependencies may cause issues")
```

### Import Validation Pattern

```python
def validate_imports():
    """Validate all required imports work."""

    required_imports = [
        ("datasets", "load_dataset"),
        ("transformers", "AutoTokenizer"),
        ("trl", "SFTTrainer"),
        ("sentence_transformers", "SentenceTransformer"),
        ("datasketch", "MinHash"),
    ]

    missing = []

    for module_name, attr_name in required_imports:
        try:
            module = __import__(module_name)
            getattr(module, attr_name)
        except ImportError:
            missing.append(module_name)
        except AttributeError:
            print(f"WARNING: {module_name} missing {attr_name}")

    if missing:
        raise ImportError(f"Missing required packages: {missing}")

    print("All required imports validated")


# Run at pipeline start
validate_imports()
```

---

## Complete Production Pipeline Example

Putting it all together:

```python
#!/usr/bin/env python3
"""
Production-ready dataset processing pipeline.
Includes: error handling, checkpointing, parallelism, dependency validation.
"""

import json
import argparse
from pathlib import Path
from datetime import datetime
from multiprocessing import Pool, cpu_count
from functools import partial

# Validate dependencies first
def validate_environment():
    """Ensure all dependencies are available."""
    required = [
        "datasets",
        "transformers",
        "sentence_transformers",
        "datasketch"
    ]

    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        raise ImportError(f"Missing: {missing}. Run: pip install {' '.join(missing)}")

validate_environment()

# Now import everything
from datasets import load_dataset
from transformers import AutoTokenizer
from datasketch import MinHash, MinHashLSH


class ProductionPipeline:
    """Production dataset processing pipeline."""

    def __init__(
        self,
        input_path: str,
        output_dir: str,
        model_name: str = "meta-llama/Llama-3.1-8B",
        max_tokens: int = 4096,
        num_workers: int = None
    ):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_tokens = max_tokens
        self.num_workers = num_workers or max(1, cpu_count() - 1)

        # State tracking
        self.stats = {
            "input_records": 0,
            "valid_records": 0,
            "filtered_records": 0,
            "deduplicated": 0,
            "final_records": 0,
            "errors": []
        }

    def run(self) -> dict:
        """Execute full pipeline."""

        print(f"Starting pipeline: {datetime.now().isoformat()}")
        print(f"Input: {self.input_path}")
        print(f"Output: {self.output_dir}")
        print(f"Workers: {self.num_workers}")

        # Stage 1: Load and validate
        print("\n[1/4] Loading and validating...")
        data = self._load_data()
        self.stats["input_records"] = len(data)

        # Stage 2: Format and filter
        print("\n[2/4] Formatting and filtering...")
        formatted = self._format_data(data)
        self.stats["valid_records"] = len(formatted)

        # Stage 3: Quality filter
        print("\n[3/4] Quality filtering...")
        filtered = self._quality_filter(formatted)
        self.stats["filtered_records"] = len(filtered)

        # Stage 4: Deduplicate
        print("\n[4/4] Deduplicating...")
        final = self._deduplicate(filtered)
        self.stats["final_records"] = len(final)
        self.stats["deduplicated"] = len(filtered) - len(final)

        # Save results
        self._save_results(final)

        # Report
        self._print_report()

        return self.stats

    def _load_data(self) -> list[dict]:
        """Load data with error handling."""
        data = []
        errors = 0

        with open(self.input_path, 'r', encoding='utf-8', errors='replace') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                    if "messages" in record:
                        data.append(record)
                    else:
                        errors += 1
                except json.JSONDecodeError:
                    errors += 1

        if errors > 0:
            self.stats["errors"].append(f"Load: {errors} invalid records")

        return data

    def _format_data(self, data: list[dict]) -> list[dict]:
        """Format data for training."""

        def format_single(record: dict) -> dict:
            try:
                text = self.tokenizer.apply_chat_template(
                    record["messages"],
                    tokenize=False,
                    add_generation_prompt=False
                )

                tokens = self.tokenizer.encode(text)
                if len(tokens) > self.max_tokens:
                    return None

                return {
                    "text": text,
                    "token_count": len(tokens),
                    "num_turns": len(record["messages"])
                }
            except Exception:
                return None

        # Process in parallel
        with Pool(self.num_workers) as pool:
            results = pool.map(format_single, data)

        return [r for r in results if r is not None]

    def _quality_filter(self, data: list[dict]) -> list[dict]:
        """Apply quality filters."""

        filtered = []

        for record in data:
            # Minimum length
            if record["token_count"] < 10:
                continue

            # Minimum content
            if len(record["text"].strip()) < 50:
                continue

            filtered.append(record)

        return filtered

    def _deduplicate(self, data: list[dict]) -> list[dict]:
        """Deduplicate using MinHash LSH."""

        lsh = MinHashLSH(threshold=0.8, num_perm=128)

        unique = []

        for i, record in enumerate(data):
            # Create MinHash
            mh = MinHash(num_perm=128)
            for word in record["text"].split():
                mh.update(word.encode('utf-8'))

            # Check for duplicates
            duplicates = lsh.query(mh)

            if not duplicates:
                lsh.insert(f"doc_{i}", mh)
                unique.append(record)

        return unique

    def _save_results(self, data: list[dict]):
        """Save final dataset."""

        output_path = self.output_dir / "processed_dataset.jsonl"

        with open(output_path, 'w') as f:
            for record in data:
                f.write(json.dumps(record) + '\n')

        # Save stats
        stats_path = self.output_dir / "pipeline_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(self.stats, f, indent=2)

    def _print_report(self):
        """Print pipeline report."""

        print("\n" + "="*50)
        print("PIPELINE REPORT")
        print("="*50)
        print(f"Input records:     {self.stats['input_records']:,}")
        print(f"Valid format:      {self.stats['valid_records']:,}")
        print(f"After filtering:   {self.stats['filtered_records']:,}")
        print(f"Duplicates found:  {self.stats['deduplicated']:,}")
        print(f"Final records:     {self.stats['final_records']:,}")

        if self.stats["errors"]:
            print("\nWarnings:")
            for err in self.stats["errors"]:
                print(f"  - {err}")

        retention = (self.stats['final_records'] / self.stats['input_records'] * 100
                    if self.stats['input_records'] > 0 else 0)
        print(f"\nRetention rate: {retention:.1f}%")
        print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Production dataset pipeline")
    parser.add_argument("input", help="Input JSONL file")
    parser.add_argument("--output", default="./output", help="Output directory")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B", help="Tokenizer model")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max tokens per example")
    parser.add_argument("--workers", type=int, default=None, help="Number of workers")

    args = parser.parse_args()

    pipeline = ProductionPipeline(
        input_path=args.input,
        output_dir=args.output,
        model_name=args.model,
        max_tokens=args.max_tokens,
        num_workers=args.workers
    )

    pipeline.run()
```

---

## Key Takeaways

### Error Handling
- Always validate input data before processing
- Use graceful degradation with fallback strategies
- Log errors without stopping the pipeline
- Implement recovery callbacks during training

### State Management
- Checkpoint frequently during long operations
- Use streaming for datasets that don't fit in memory
- Cache expensive computations (embeddings, deduplication)
- Track progress for resumable pipelines

### Concurrency
- Use multiprocessing for CPU-bound tasks
- Use GPU batching for embedding computation
- Use HuggingFace `num_proc` for dataset operations
- Use async for I/O-bound operations

### Dependencies
- Pin versions in requirements.txt
- Use conda or Docker for full reproducibility
- Validate dependencies before running pipelines
- Document environment setup clearly

---

## Next Steps

- **Chapter 8**: Evaluate your processed datasets
- **Chapter 6**: Learn the tools in detail
- **Chapter 4**: Deep dive into quality metrics
