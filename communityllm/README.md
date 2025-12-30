# CommunityLLM Dataset

**Fine-tuning dataset for community organizing knowledge**

## Overview

CommunityLLM is a fine-tuning project targeting community organizing knowledge, designed to create an AI assistant that helps cooperatives, mutual aid networks, nonprofits, unions, and other community organizations with practical guidance on organizing, governance, and collective action.

**Target Model:** OLMo-3 32B Think
**Dataset Goal:** ~100,000 examples across 10 categories
**Token Budget per Example:** Up to 65K tokens (leveraging 500K context window)

## The Core Concept: Structured Knowledge Packages

Each training example is a **complete, multi-section knowledge package**—not just Q&A pairs. The model learns *how to think* about domains holistically.

### 5-Section Example Structure

| Section | Purpose | Content Type |
|---------|---------|--------------|
| 1. Foundational Knowledge | What is this domain/concept? | Theory, definitions, principles |
| 2. Example Library | Concrete instances | Many real-world examples |
| 3. Universal Templates | Reusable frameworks | Templates applicable across org types |
| 4. Context Writing | How to situate/frame | Contextualization guidance |
| 5. Generated Samples | Demonstrated application | Actual outputs showing proper use |

## Directory Structure

```
communityllm/
├── README.md                     # This file
├── schema/
│   └── example-schema.json       # JSON schema for training examples
├── templates/
│   ├── master-template.md        # Master template documentation
│   └── category-templates/       # Category-specific templates
│       ├── 01-community-organizing/
│       ├── 02-canvassing-outreach/
│       ├── 03-consensus-decision-making/
│       ├── 04-mutual-aid/
│       ├── 05-cooperation-collective-ownership/
│       ├── 06-interpersonal-skills/
│       ├── 07-peer-support/
│       ├── 08-knowledge-management/
│       ├── 09-leadership-development/
│       └── 10-emergency-resilience/
├── examples/
│   ├── manual/                   # Hand-crafted examples
│   │   └── [category]/
│   └── generated/                # Pipeline-generated examples
├── knowledge-base/               # Source knowledge for generation
│   └── 08-knowledge-management/
│       ├── theory/
│       ├── case-studies/
│       └── templates/
└── docs/
    ├── architecture.md           # System architecture
    ├── quality-criteria.md       # Quality standards
    └── generation-pipeline.md    # (future) Pipeline documentation
```

## 10 Dataset Categories

| # | Category | Target Examples | Description |
|---|----------|-----------------|-------------|
| 1 | Community Organizing Foundations | 10,000 | Theory, campaigns, strategy, power analysis |
| 2 | Canvassing & Outreach | 10,000 | Scripts, deep canvassing, objection handling |
| 3 | Consensus & Decision-Making | 10,000 | Facilitation, meetings, conflict in groups |
| 4 | Mutual Aid & Solidarity | 10,000 | Networks, resource distribution, sustainability |
| 5 | Cooperation & Collective Ownership | 10,000 | Worker co-ops, housing, platform co-ops |
| 6 | Interpersonal Skills | 10,000 | NVC, active listening, conflict resolution |
| 7 | Peer Support / One World | 10,000 | Crisis response, mental health, substance use |
| 8 | Documentation & Knowledge Management | 10,000 | Meeting minutes, SOPs, grant writing |
| 9 | Leadership Development | 10,000 | Training design, onboarding, succession |
| 10 | Emergency & Resilience | 10,000 | Disaster response, community safety, digital security |

## Getting Started

### Creating Manual Examples

1. **Read the master template:** `templates/master-template.md`
2. **Review the schema:** `schema/example-schema.json`
3. **Study existing examples:** `examples/manual/08-knowledge-management/`
4. **Check quality criteria:** `docs/quality-criteria.md`
5. **Create your example** following the 5-section structure

### Validating Examples

```bash
# Validate against JSON schema
jsonschema -i examples/manual/08-knowledge-management/meeting-minutes-fundamentals.json schema/example-schema.json
```

## Political Neutrality

**CommunityLLM must be usable by any organization.** All examples must be politically neutral:

- Focus on *processes* and *skills*, not political positions
- Use examples from diverse political orientations
- Frame concepts universally
- Test: Would this example work equally well for a conservative church group and a progressive union?

See `docs/quality-criteria.md` for detailed neutrality guidelines.

## Current Status

- [x] Repository structure created
- [x] JSON schema defined
- [x] Master template documented
- [x] Quality criteria established
- [x] First proof-of-concept example (meeting minutes)
- [ ] Additional manual examples
- [ ] MCP server architecture
- [ ] Kestra workflow orchestration
- [ ] Automated generation pipeline

## Related Resources

- Parent repository: [fine-tuning-dataset-manual](../) - General LLM fine-tuning documentation
- Target model: [OLMo](https://allenai.org/olmo) by Allen Institute for AI

## Contributing

See `docs/quality-criteria.md` for the standards all contributions must meet. All examples require:

1. Schema validation
2. Political neutrality review
3. Peer review before merge

## License

MIT License - See parent repository for details.

---

*CommunityLLM is a project of Optimal Living Systems (OLS), a mutual aid nonprofit.*
