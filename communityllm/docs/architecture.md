# CommunityLLM Dataset Architecture

## Overview

This document describes the architecture for creating and managing the CommunityLLM fine-tuning dataset. The system is designed to scale from manual example creation to automated generation while maintaining quality standards.

---

## Example Structure

### The 5-Section Knowledge Package

Each training example contains five interconnected sections that form a complete knowledge package:

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING EXAMPLE                         │
├─────────────────────────────────────────────────────────────┤
│  Section 1: Foundational Knowledge                          │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ • Definition                                         │   │
│  │ • Core Principles (3-5)                              │   │
│  │ • Theoretical Framework                              │   │
│  │ • Key Terms (5-10)                                   │   │
│  │ • Historical Context                                 │   │
│  └─────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│  Section 2: Example Library                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ • Real-world examples (5+)                           │   │
│  │ • Multiple organization types                        │   │
│  │ • Varied contexts and scales                         │   │
│  │ • Lessons learned                                    │   │
│  └─────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│  Section 3: Universal Templates                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ • Reusable frameworks (3+)                           │   │
│  │ • {{variable}} placeholders                          │   │
│  │ • Adaptation notes per org type                      │   │
│  └─────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│  Section 4: Context Writing                                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ • Audience considerations                            │   │
│  │ • Situational factors                                │   │
│  │ • Framing patterns                                   │   │
│  │ • Common pitfalls                                    │   │
│  └─────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│  Section 5: Generated Samples                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ • Complete sample outputs (3+)                       │   │
│  │ • Realistic scenarios                                │   │
│  │ • Quality annotations                                │   │
│  └─────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│  Conversation                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ • System prompt                                      │   │
│  │ • Background context (Sections 1-4)                  │   │
│  │ • User request (realistic scenario)                  │   │
│  │ • Assistant response (demonstrates knowledge)        │   │
│  │ • [Optional additional turns]                        │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### How Sections Become Training Data

The 5 sections are assembled into training format:

```
System Context
    ↓
Background Knowledge (Sections 1-4 as reference material)
    ↓
Realistic User Request
    ↓
High-Quality Assistant Response
    ↓
[Optional: Additional conversation turns]
```

**JSONL Output:**
```json
{
  "messages": [
    {"role": "system", "content": "[CommunityLLM persona + domain context]"},
    {"role": "user", "content": "[Background from sections 1-4]\n\n---\n\n[Specific request]"},
    {"role": "assistant", "content": "[Response demonstrating knowledge application]"}
  ]
}
```

---

## Data Flow Architecture

### Phase 1: Manual Creation (Current)

```
┌──────────────────┐
│  Human Author    │
│  - Writes content│
│  - Uses templates│
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  JSON Example    │
│  (5 sections)    │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Schema Validate │
│  (automated)     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Peer Review     │
│  (quality check) │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  examples/manual/│
└──────────────────┘
```

### Phase 2: MCP-Assisted Generation (Future)

```
┌─────────────────────────────────────────────────────────────────┐
│                    KESTRA ORCHESTRATION                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │ Knowledge   │    │ Template    │    │ Quality     │         │
│  │ Base MCP    │    │ Engine MCP  │    │ Validator   │         │
│  │             │    │             │    │ MCP         │         │
│  │ - Theory    │    │ - Generates │    │             │         │
│  │ - Cases     │    │   variations│    │ - Format    │         │
│  │ - Templates │    │ - Instantiate│   │ - Diversity │         │
│  │ - Examples  │    │   templates │    │ - Neutrality│         │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘         │
│         │                  │                  │                 │
│         └────────┬─────────┴─────────┬────────┘                 │
│                  │                   │                          │
│                  ▼                   ▼                          │
│         ┌─────────────────────────────────┐                     │
│         │      CLAUDE API AGENT           │                     │
│         │                                 │                     │
│         │  - Orchestrates MCP calls       │                     │
│         │  - Writes complete examples     │                     │
│         │  - Uses knowledge + templates   │                     │
│         │  - Generates conversations      │                     │
│         └─────────────┬───────────────────┘                     │
│                       │                                          │
│                       ▼                                          │
│         ┌─────────────────────────────────┐                     │
│         │      GENERATED EXAMPLES         │                     │
│         │      (examples/generated/)      │                     │
│         └─────────────────────────────────┘                     │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## MCP Server Specifications (Planned)

### 1. Knowledge Base MCP

**Purpose:** Serves foundational knowledge, case studies, and reference materials.

**Endpoints:**
```
/theory/{category}/{topic}     → Returns theoretical foundations
/examples/{category}           → Returns real-world examples
/templates/{category}/{type}   → Returns template structures
/terms/{category}              → Returns key terminology
```

**Data Sources:**
- `knowledge-base/` directory
- Curated external sources
- Validated community contributions

### 2. Template Engine MCP

**Purpose:** Generates variations, instantiates templates with specific values.

**Endpoints:**
```
/instantiate                   → Fills template with provided values
/vary/{template_id}            → Generates variations of a template
/adapt/{template_id}/{org_type}→ Adapts template for org type
/combine                       → Combines multiple templates
```

**Capabilities:**
- Variable substitution
- Conditional section inclusion
- Organization-type adaptation
- Scale-appropriate modifications

### 3. Quality Validator MCP

**Purpose:** Checks quality, diversity, and neutrality of generated content.

**Endpoints:**
```
/validate/schema               → JSON schema validation
/validate/neutrality           → Political neutrality check
/validate/diversity            → Organization type coverage
/validate/quality              → Content quality scoring
/validate/complete             → Full validation pipeline
```

**Checks:**
- Schema compliance
- Token budget
- Neutrality language patterns
- Diversity requirements
- Template syntax

---

## Category Architecture

### Category 8: Knowledge Management (Prototype)

This category serves as the prototype for the entire system.

**Why Knowledge Management First:**
- BoK/Knowledge Management is foundational infrastructure
- Templates and documentation are concrete, verifiable
- Outputs are tangible (documents, formats, procedures)
- Success is measurable

**Subcategories:**
```
08-knowledge-management/
├── meeting-documentation/     # Minutes, agendas, records
├── policy-procedures/         # SOPs, bylaws, policies
├── grant-writing/             # Proposals, reports, budgets
├── organizational-memory/     # Knowledge transfer, archives
├── communication/             # Newsletters, announcements
└── training-materials/        # Guides, handbooks, curricula
```

### Category Interdependencies

Knowledge Management underpins all other categories:

```
                    ┌──────────────────────┐
                    │  08. Knowledge       │
                    │  Management (Core)   │
                    └──────────┬───────────┘
                               │
           ┌───────────────────┼───────────────────┐
           │                   │                   │
           ▼                   ▼                   ▼
   ┌───────────────┐   ┌───────────────┐   ┌───────────────┐
   │ 01. Organizing│   │ 03. Consensus │   │ 09. Leadership│
   │    Templates  │   │    Templates  │   │    Templates  │
   └───────────────┘   └───────────────┘   └───────────────┘
           │                   │                   │
           ▼                   ▼                   ▼
   [Campaign Docs]     [Meeting Docs]      [Training Docs]
```

---

## Token Budget Strategy

### Why Large Context (65K tokens)?

OLMo-3 32B Think has a 500K context window. We leverage this by providing:

1. **Rich background knowledge** (40-50K tokens)
   - The model sees comprehensive domain knowledge
   - Learns to synthesize from extensive context

2. **Realistic conversation** (5-15K tokens)
   - Demonstrates knowledge application
   - Shows appropriate response length and depth

### Token Distribution by Section

```
┌────────────────────────────────────────────────────────────┐
│                    65K TOKEN BUDGET                         │
├────────────────────────────────────────────────────────────┤
│ ████████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  │
│ Foundational (5-10K)                                        │
├────────────────────────────────────────────────────────────┤
│ ██████████████████████████████████████░░░░░░░░░░░░░░░░░░░  │
│ Example Library (15-25K)                                    │
├────────────────────────────────────────────────────────────┤
│ ████████████████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  │
│ Universal Templates (10-15K)                                │
├────────────────────────────────────────────────────────────┤
│ ████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  │
│ Context Writing (5-10K)                                     │
├────────────────────────────────────────────────────────────┤
│ ██████████████████████████████████░░░░░░░░░░░░░░░░░░░░░░░  │
│ Generated Samples (10-20K)                                  │
├────────────────────────────────────────────────────────────┤
│ ████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  │
│ Conversation (2-5K)                                         │
└────────────────────────────────────────────────────────────┘
```

---

## Quality Assurance Architecture

### Validation Pipeline

```
┌──────────────────┐
│  New Example     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐     ┌─────────────┐
│  Schema Check    │────►│  FAIL: Fix  │
│  (automated)     │     │  schema     │
└────────┬─────────┘     └─────────────┘
         │ PASS
         ▼
┌──────────────────┐     ┌─────────────┐
│  Token Count     │────►│  FAIL: Trim │
│  (automated)     │     │  or expand  │
└────────┬─────────┘     └─────────────┘
         │ PASS
         ▼
┌──────────────────┐     ┌─────────────┐
│  Neutrality      │────►│  FAIL:      │
│  Check           │     │  Revise     │
└────────┬─────────┘     └─────────────┘
         │ PASS
         ▼
┌──────────────────┐     ┌─────────────┐
│  Diversity       │────►│  FAIL: Add  │
│  Check           │     │  variety    │
└────────┬─────────┘     └─────────────┘
         │ PASS
         ▼
┌──────────────────┐     ┌─────────────┐
│  Peer Review     │────►│  FAIL:      │
│  (manual)        │     │  Revise     │
└────────┬─────────┘     └─────────────┘
         │ PASS
         ▼
┌──────────────────┐
│  APPROVED        │
│  → Dataset       │
└──────────────────┘
```

---

## Cost Estimates

### Generation Costs (Claude API)

| Scale | Examples | Avg Tokens/Ex | Total Tokens | Est. Cost |
|-------|----------|---------------|--------------|-----------|
| Current (manual) | 100 | 30K | 3M | $50-100 |
| Pilot | 1,000 | 40K | 40M | $200-400 |
| Target | 10,000 | 50K | 500M | $2,000-4,000 |
| Ambitious | 100,000 | 50K | 5B | $20,000-40,000 |

### Training Costs (OLMo)

| Dataset Size | Tokens | Training Time | Est. Cost |
|--------------|--------|---------------|-----------|
| 1,000 examples | 50M | 5-10 hrs | $25-50 |
| 10,000 examples | 500M | 40-60 hrs | $100-200 |
| 100,000 examples | 5B | 100-200 hrs | $300-600 |

### Full Pipeline Estimate

| Phase | Low Estimate | High Estimate |
|-------|--------------|---------------|
| Manual creation (100 examples) | $0 (volunteer) | $500 (contractor) |
| MCP development | $500 | $2,000 |
| Kestra setup | $200 | $500 |
| Generation (10K examples) | $2,000 | $4,000 |
| Quality review | $500 | $2,000 |
| Training | $100 | $600 |
| **Total** | **$3,300** | **$9,600** |

---

## Open Questions

### Architecture Questions

1. **Section composition:** Are the 5 sections meant to exist *within every single 65K example*, or are they 5 different *types* of content composed together differently?

   **Current assumption:** Each example contains all 5 sections as a complete knowledge package.

2. **MCP server boundaries:** How does the 5-section structure relate to the 3 MCP servers? Is Template Engine MCP responsible for assembling sections?

   **Current assumption:** Knowledge Base serves sections 1-2, Template Engine serves section 3, Claude agent assembles sections 4-5 and conversation.

### Scope Questions

3. **Knowledge Management as infrastructure:** Is BoK/Knowledge Management one of the 10 categories (Category 8), or does it *span all categories* as underlying infrastructure?

   **Current assumption:** It's Category 8, but templates and documentation patterns from it support all other categories.

4. **Template variations:** "1000s of samples" in Section 3—template variations that get instantiated into multiple examples? Or 1000s of finished examples?

   **Current assumption:** Templates are reusable; a single template with variations can generate many training examples.

---

## Roadmap

### Phase 1: Foundation (Current)
- [x] Define 5-section structure
- [x] Create JSON schema
- [x] Build master template
- [x] Create first proof-of-concept example
- [x] Establish quality criteria
- [ ] Create 10-20 manual examples for Category 8

### Phase 2: Pilot Generation
- [ ] Build Knowledge Base MCP (basic)
- [ ] Build Template Engine MCP (basic)
- [ ] Create Kestra workflow (basic)
- [ ] Generate 100-500 examples
- [ ] Validate and refine pipeline

### Phase 3: Scale
- [ ] Expand to all 10 categories
- [ ] Build Quality Validator MCP
- [ ] Automate quality checking
- [ ] Generate target dataset (10K-100K)
- [ ] Training and evaluation

---

## References

- [Kestra.io](https://kestra.io/) - Workflow orchestration
- [Model Context Protocol](https://modelcontextprotocol.io/) - MCP specification
- [OLMo](https://allenai.org/olmo) - Target model
- [Parent manual](../) - General fine-tuning documentation
