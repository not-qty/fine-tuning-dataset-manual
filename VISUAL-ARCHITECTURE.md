# Visual Architecture Guide

**Visual Mental Model for LLM Fine-Tuning Dataset Engineering**

This document provides visual representations of the manual's structure, concepts, and workflows.

---

## Layer Hierarchy

The manual follows a **progressive learning architecture** with five distinct layers:

```mermaid
graph TB
    subgraph Layer5["Layer 5: Reference & Attribution"]
        SOURCES["SOURCES.md<br/>70+ Official Links"]
    end

    subgraph Layer4["Layer 4: Validation & Assessment"]
        CH8["Chapter 8: Evaluation<br/>Metrics & Benchmarks"]
    end

    subgraph Layer3["Layer 3: Production Optimization"]
        CH4["Chapter 4: Data Quality<br/>Filtering & Cleaning"]
        CH7["Chapter 7: Unsloth<br/>Framework Optimization"]
    end

    subgraph Layer2["Layer 2: Implementation"]
        CH3["Chapter 3: Instruction Tuning<br/>Format Patterns"]
        CH5["Chapter 5: Format Schemas<br/>JSONL/ChatML/ShareGPT"]
        CH6["Chapter 6: Tools<br/>Libraries & Pipelines"]
    end

    subgraph Layer1["Layer 1: Foundation"]
        CH1["Chapter 1: Introduction<br/>Purpose & Scope"]
        CH2["Chapter 2: Dataset Design<br/>Core Principles"]
    end

    Layer1 --> Layer2
    Layer2 --> Layer3
    Layer3 --> Layer4
    Layer4 --> Layer5

    style Layer1 fill:#e8f5e9,stroke:#4caf50,stroke-width:2px
    style Layer2 fill:#e3f2fd,stroke:#2196f3,stroke-width:2px
    style Layer3 fill:#fff3e0,stroke:#ff9800,stroke-width:2px
    style Layer4 fill:#fce4ec,stroke:#e91e63,stroke-width:2px
    style Layer5 fill:#f3e5f5,stroke:#9c27b0,stroke-width:2px
```

---

## Data Flow Pipeline

How data moves from raw input to trained model:

```mermaid
flowchart LR
    subgraph Input["1. Input Stage"]
        RAW["Raw Data<br/>Text, JSON, CSV"]
        EXISTING["Existing Datasets<br/>HuggingFace Hub"]
    end

    subgraph Design["2. Design Stage"]
        TYPE["Choose Type<br/>Instruction/Chat/Preference"]
        SIZE["Determine Size<br/>30-50 → 100 → 1000+"]
    end

    subgraph Format["3. Format Stage"]
        SCHEMA["Apply Schema<br/>JSONL/ChatML/ShareGPT"]
        TEMPLATE["Apply Template<br/>Llama/Mistral/Alpaca"]
    end

    subgraph Quality["4. Quality Stage"]
        FILTER["Filter<br/>Perplexity/CLIP"]
        DEDUP["Deduplicate<br/>MinHash/Bloom"]
        VALIDATE["Validate<br/>Format/Tokens"]
    end

    subgraph Train["5. Training Stage"]
        PACK["Pack Dataset<br/>Memory Efficiency"]
        TRAIN["Fine-Tune<br/>SFT/DPO/RLHF"]
    end

    subgraph Eval["6. Evaluation Stage"]
        METRICS["Measure<br/>Loss/Perplexity"]
        BENCH["Benchmark<br/>MMLU/HumanEval"]
        DEPLOY["Deploy<br/>Production"]
    end

    RAW --> TYPE
    EXISTING --> TYPE
    TYPE --> SIZE
    SIZE --> SCHEMA
    SCHEMA --> TEMPLATE
    TEMPLATE --> FILTER
    FILTER --> DEDUP
    DEDUP --> VALIDATE
    VALIDATE --> PACK
    PACK --> TRAIN
    TRAIN --> METRICS
    METRICS --> BENCH
    BENCH --> DEPLOY

    style Input fill:#fff9c4,stroke:#f9a825
    style Design fill:#e8f5e9,stroke:#4caf50
    style Format fill:#e3f2fd,stroke:#2196f3
    style Quality fill:#fff3e0,stroke:#ff9800
    style Train fill:#fce4ec,stroke:#e91e63
    style Eval fill:#f3e5f5,stroke:#9c27b0
```

---

## Format Decision Tree

Choose the right format for your use case:

```mermaid
flowchart TD
    START["What are you building?"] --> Q1{"Chat/Conversation<br/>Model?"}

    Q1 -->|Yes| Q2{"Multi-turn<br/>conversations?"}
    Q1 -->|No| Q3{"Instruction-following<br/>model?"}

    Q2 -->|Yes| SHAREGPT["ShareGPT Format<br/>→ Chapter 5"]
    Q2 -->|No| CHATML["ChatML Format<br/>→ Chapter 5"]

    Q3 -->|Yes| Q4{"Using Unsloth?"}
    Q3 -->|No| Q5{"Preference/RLHF<br/>training?"}

    Q4 -->|Yes| ALPACA["Alpaca Format<br/>+ {INPUT}/{OUTPUT}<br/>→ Chapter 7"]
    Q4 -->|No| ALPACA2["Alpaca Format<br/>→ Chapter 3"]

    Q5 -->|Yes| PREF["Preference Format<br/>prompt/chosen/rejected<br/>→ Chapter 2"]
    Q5 -->|No| CORPUS["Raw Corpus<br/>Language Modeling<br/>→ Chapter 2"]

    style START fill:#fff9c4,stroke:#f9a825,stroke-width:2px
    style SHAREGPT fill:#c8e6c9,stroke:#4caf50,stroke-width:2px
    style CHATML fill:#c8e6c9,stroke:#4caf50,stroke-width:2px
    style ALPACA fill:#bbdefb,stroke:#2196f3,stroke-width:2px
    style ALPACA2 fill:#bbdefb,stroke:#2196f3,stroke-width:2px
    style PREF fill:#ffccbc,stroke:#ff5722,stroke-width:2px
    style CORPUS fill:#e1bee7,stroke:#9c27b0,stroke-width:2px
```

---

## Quality Pipeline Architecture

The quality assurance process:

```mermaid
flowchart TB
    subgraph Pre["Pre-Processing"]
        direction TB
        LANG["Language Detection<br/>fastText > 0.8"]
        TOX["Toxicity Filter<br/>Detoxify"]
        LEN["Length Filter<br/>Token limits"]
    end

    subgraph Dedup["Deduplication"]
        direction TB
        EXACT["Exact Match<br/>Hash-based"]
        FUZZY["Fuzzy Match<br/>MinHash LSH"]
        SEM["Semantic<br/>Embedding similarity"]
    end

    subgraph Valid["Validation"]
        direction TB
        FMT["Format Check<br/>JSON/Schema"]
        TOK["Token Count<br/>< 16,385"]
        ROLE["Role Validation<br/>system/user/assistant"]
    end

    subgraph Stats["Statistics"]
        direction TB
        DIV["Diversity Metrics<br/>Lexical/Semantic"]
        BAL["Balance Check<br/>Category distribution"]
        QUAL["Quality Score<br/>Perplexity < threshold"]
    end

    INPUT["Raw Dataset"] --> Pre
    Pre --> Dedup
    Dedup --> Valid
    Valid --> Stats
    Stats --> OUTPUT["Clean Dataset"]

    style Pre fill:#ffecb3,stroke:#ffc107
    style Dedup fill:#c8e6c9,stroke:#4caf50
    style Valid fill:#bbdefb,stroke:#2196f3
    style Stats fill:#e1bee7,stroke:#9c27b0
```

---

## Tool Ecosystem Map

Tools organized by function:

```mermaid
mindmap
    root((Dataset<br/>Engineering))
        Loading
            HuggingFace Datasets
            load_dataset()
            Streaming
        Processing
            Filtering
                fastText
                CLIP
            Deduplication
                datasketch
                MinHash LSH
            Transformation
                map()
                filter()
        Formatting
            ChatML
            ShareGPT
            Alpaca
            apply_chat_template()
        Training
            HuggingFace TRL
                SFTTrainer
                DPOTrainer
            Unsloth
                4-bit Quantization
                LoRA
        Evaluation
            Perplexity
            ROUGE/BLEU
            MMLU
            HumanEval
            EleutherAI Harness
```

---

## Chapter Dependency Graph

Prerequisites and relationships:

```mermaid
flowchart LR
    CH1["Ch 1<br/>Intro"] --> CH2["Ch 2<br/>Design"]

    CH2 --> CH3["Ch 3<br/>Instruction"]
    CH2 --> CH5["Ch 5<br/>Formats"]

    CH3 --> CH4["Ch 4<br/>Quality"]
    CH5 --> CH4

    CH5 --> CH6["Ch 6<br/>Tools"]
    CH4 --> CH6

    CH6 --> CH7["Ch 7<br/>Unsloth"]
    CH5 --> CH7

    CH6 --> CH8["Ch 8<br/>Evaluation"]
    CH7 --> CH8

    SOURCES["Sources"] -.-> CH1
    SOURCES -.-> CH2
    SOURCES -.-> CH3
    SOURCES -.-> CH4
    SOURCES -.-> CH5
    SOURCES -.-> CH6
    SOURCES -.-> CH7
    SOURCES -.-> CH8

    style CH1 fill:#e8f5e9,stroke:#4caf50
    style CH2 fill:#e8f5e9,stroke:#4caf50
    style CH3 fill:#e3f2fd,stroke:#2196f3
    style CH4 fill:#fff3e0,stroke:#ff9800
    style CH5 fill:#e3f2fd,stroke:#2196f3
    style CH6 fill:#e3f2fd,stroke:#2196f3
    style CH7 fill:#fff3e0,stroke:#ff9800
    style CH8 fill:#fce4ec,stroke:#e91e63
    style SOURCES fill:#f3e5f5,stroke:#9c27b0
```

---

## Training Approach Comparison

```mermaid
flowchart TB
    subgraph SFT["Supervised Fine-Tuning"]
        SFT_IN["Input: Instruction/Response pairs"]
        SFT_PROC["Process: Minimize cross-entropy loss"]
        SFT_OUT["Output: Follows instructions"]
        SFT_IN --> SFT_PROC --> SFT_OUT
    end

    subgraph DPO["Direct Preference Optimization"]
        DPO_IN["Input: Chosen/Rejected pairs"]
        DPO_PROC["Process: Learn preference ranking"]
        DPO_OUT["Output: Prefers better responses"]
        DPO_IN --> DPO_PROC --> DPO_OUT
    end

    subgraph RLHF["RLHF Pipeline"]
        RLHF_IN["Input: Human feedback"]
        RLHF_RM["Train: Reward Model"]
        RLHF_PPO["Optimize: PPO"]
        RLHF_OUT["Output: Aligned behavior"]
        RLHF_IN --> RLHF_RM --> RLHF_PPO --> RLHF_OUT
    end

    BASE["Base Model"] --> SFT
    SFT --> DPO
    SFT --> RLHF

    style SFT fill:#c8e6c9,stroke:#4caf50,stroke-width:2px
    style DPO fill:#bbdefb,stroke:#2196f3,stroke-width:2px
    style RLHF fill:#ffccbc,stroke:#ff5722,stroke-width:2px
```

---

## Dataset Size Progression

```mermaid
gantt
    title Dataset Size by Development Stage
    dateFormat X
    axisFormat %s

    section Stages
    Proof of Concept (30-50)    :poc, 0, 50
    Minimum Viable (100)        :min, 0, 100
    Development (500)           :dev, 0, 500
    Production (1000+)          :prod, 0, 1000
    Optimal (10000+)            :opt, 0, 10000
```

```
Stage           | Examples | Quality Focus          | Source
----------------|----------|------------------------|--------
Proof of Concept| 30-50    | High quality essential | OpenAI
Minimum Viable  | 100      | Format validation      | Unsloth
Development     | 500      | Diversity balance      | General
Production      | 1,000+   | Full pipeline          | Unsloth
Optimal Results | 10,000+  | Statistical robustness | Research
```

---

## Error Recovery Flow

What happens when things go wrong:

```mermaid
flowchart TD
    START["Process Dataset"] --> CHECK{"Validation<br/>Passed?"}

    CHECK -->|Yes| CONTINUE["Continue Pipeline"]
    CHECK -->|No| ERROR["Error Detected"]

    ERROR --> TYPE{"Error Type?"}

    TYPE -->|Format| FMT_FIX["Fix JSON/Schema<br/>→ Ch 4, Ch 5"]
    TYPE -->|Token Limit| TOK_FIX["Truncate/Split<br/>→ Ch 5"]
    TYPE -->|Quality| QUAL_FIX["Filter/Clean<br/>→ Ch 4"]
    TYPE -->|Duplicate| DUP_FIX["Deduplicate<br/>→ Ch 4"]

    FMT_FIX --> RETRY["Retry Validation"]
    TOK_FIX --> RETRY
    QUAL_FIX --> RETRY
    DUP_FIX --> RETRY

    RETRY --> CHECK

    CONTINUE --> TRAIN["Training"]

    TRAIN --> TRAIN_CHECK{"Training<br/>Issues?"}

    TRAIN_CHECK -->|Loss spike| LOSS_FIX["Check data quality<br/>Reduce LR"]
    TRAIN_CHECK -->|Overfitting| OVER_FIX["More data<br/>Early stopping"]
    TRAIN_CHECK -->|OOM| MEM_FIX["Reduce batch<br/>Enable packing"]
    TRAIN_CHECK -->|Success| DONE["Evaluation"]

    LOSS_FIX --> TRAIN
    OVER_FIX --> TRAIN
    MEM_FIX --> TRAIN

    style ERROR fill:#ffcdd2,stroke:#f44336
    style DONE fill:#c8e6c9,stroke:#4caf50
```

---

## Navigation Quick Reference

### Color Legend

| Color | Layer | Focus |
|-------|-------|-------|
| Green | Foundation | Concepts & Design |
| Blue | Implementation | Formats & Tools |
| Orange | Optimization | Quality & Framework |
| Pink | Assessment | Evaluation & Metrics |
| Purple | Reference | Sources & Attribution |

### "You Are Here" Indicators

When reading any chapter, locate yourself in the pipeline:

```
[Foundation] → [Implementation] → [Optimization] → [Assessment]
     ↓               ↓                  ↓               ↓
   Ch 1-2          Ch 3,5,6          Ch 4,7           Ch 8
```

### Quick Jump by Task

| Task | Start Here | Then |
|------|------------|------|
| New to fine-tuning | Ch 1 | Ch 2 → Ch 5 |
| Have raw data | Ch 4 | Ch 5 → Ch 6 |
| Using Unsloth | Ch 7 | Ch 5 → Ch 6 |
| Need to evaluate | Ch 8 | Ch 4 |
| Looking for tools | Ch 6 | Ch 4 |
| Format questions | Ch 5 | Ch 3 |

---

## Rendering Notes

These diagrams use **Mermaid.js** syntax and render natively in:
- GitHub (README, issues, PRs)
- GitLab
- VS Code (with Mermaid extension)
- Notion
- Obsidian
- Most modern markdown renderers

For environments without Mermaid support, use:
- [Mermaid Live Editor](https://mermaid.live) to generate SVG/PNG
- Export as images for documentation

---

*This visual guide complements the detailed content in each chapter. For comprehensive explanations, refer to the linked chapters.*
