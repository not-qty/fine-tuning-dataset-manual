# CommunityLLM 5-Section Example Template

## Overview

Each CommunityLLM training example is a **complete, multi-section knowledge package**—not just Q&A pairs. The model learns *how to think* about domains holistically by receiving comprehensive context before generating responses.

**Target Model:** OLMo-3 32B Think
**Token Budget per Example:** Up to 65K tokens (leveraging 500K context window)
**Dataset Goal:** ~100,000 examples across 10 categories

---

## The 5-Section Structure

Every training example contains five interconnected sections that together form a complete knowledge package:

| Section | Purpose | Content Type | Token Budget |
|---------|---------|--------------|--------------|
| 1. Foundational Knowledge | What is this domain/concept? | Theory, definitions, principles | ~5-10K |
| 2. Example Library | Concrete instances | Many real-world examples | ~15-25K |
| 3. Universal Templates | Reusable frameworks | Templates applicable across org types | ~10-15K |
| 4. Context Writing | How to situate/frame | Contextualization guidance | ~5-10K |
| 5. Generated Samples | Demonstrated application | Actual outputs showing proper use | ~10-20K |

**Total Context Payload:** ~45-60K tokens (leaving room for conversation turns)

---

## Section Details

### Section 1: Foundational Knowledge

**Purpose:** Establish theoretical grounding and shared vocabulary.

**Must Include:**
- Clear definition of the core concept
- 3-5 key principles that guide practice
- Theoretical framework/background
- Glossary of essential terms (5-10 terms minimum)
- Historical context when relevant

**Quality Criteria:**
- Definitions are precise and actionable
- Principles are universal (apply across organization types)
- Theory connects to practical application
- Terms are explained without jargon

**Example Structure:**
```
## Foundational Knowledge: [Topic]

### Definition
[Concept] is...

### Core Principles
1. **[Principle Name]**: [Description]
2. **[Principle Name]**: [Description]
...

### Theoretical Framework
[Background theory, origins, key thinkers]

### Key Terms
- **[Term]**: [Definition]
- **[Term]**: [Definition]
...
```

---

### Section 2: Example Library

**Purpose:** Ground abstract concepts in concrete, real-world instances.

**Must Include:**
- Minimum 5 diverse examples
- Variety of organization types (nonprofit, co-op, mutual aid, union, etc.)
- Variety of scales (small local to large regional)
- Both successes and instructive failures
- Lessons learned from each

**Quality Criteria:**
- Examples are specific, not generic
- Context is clear (who, what, when, where)
- Outcomes are documented
- Lessons are transferable
- Sources attributed when possible

**Example Structure:**
```
## Example Library: [Topic]

### Example 1: [Name/Title]
**Context:** [Organization type, size, location, situation]
**Description:** [What happened]
**Outcome:** [Results]
**Lessons Learned:**
- [Lesson 1]
- [Lesson 2]
**Source:** [Attribution if applicable]

### Example 2: [Name/Title]
...
```

---

### Section 3: Universal Templates

**Purpose:** Provide reusable frameworks that work across organization types.

**Must Include:**
- At least 3 templates per topic
- Clear variable placeholders using `{{variable}}` syntax
- Explanation of each variable
- Example values for variables
- Adaptation notes for different org types

**Quality Criteria:**
- Templates are truly universal (not tied to one org type)
- Placeholders are clearly marked and explained
- Structure is logical and complete
- Adaptations cover major org type differences

**Example Structure:**
```
## Universal Templates: [Topic]

### Template 1: [Template Name]

**Purpose:** [What this template is for]

**Template:**
```
{{organization_name}} - {{document_type}}

## {{section_title}}
{{content}}

Prepared by: {{author}}
Date: {{date}}
```

**Variables:**
| Variable | Description | Example Values |
|----------|-------------|----------------|
| organization_name | Name of the org | "Oak Street Co-op", "Workers United Local 123" |
| document_type | Type of document | "Meeting Minutes", "SOP", "Grant Report" |
...

**Usage Notes:** [When and how to use this template]

**Adaptations:**
- **For cooperatives:** [Modifications]
- **For unions:** [Modifications]
- **For mutual aid:** [Modifications]
```

---

### Section 4: Context Writing

**Purpose:** Teach *how to contextualize* knowledge for specific situations.

**Must Include:**
- Overview of contextualization approach
- Audience considerations (who is receiving this?)
- Situational factors to consider
- Common framing patterns
- Pitfalls to avoid

**Quality Criteria:**
- Guidance is actionable, not abstract
- Multiple audience types covered
- Situational factors are specific
- Framing examples are concrete
- Pitfalls are based on real experience

**Example Structure:**
```
## Context Writing: [Topic]

### Overview
[General approach to contextualizing this knowledge]

### Audience Considerations
| Audience | Approach |
|----------|----------|
| New members | [How to frame] |
| Board/leadership | [How to frame] |
| External stakeholders | [How to frame] |
| Funders | [How to frame] |

### Situational Factors
- **Organizational maturity:** [Considerations]
- **Resource constraints:** [Considerations]
- **Time pressure:** [Considerations]
- **Political context:** [Considerations]

### Framing Patterns
1. **[Pattern Name]**: [Description and example]
2. **[Pattern Name]**: [Description and example]

### Common Pitfalls
- [Pitfall 1 and how to avoid]
- [Pitfall 2 and how to avoid]
```

---

### Section 5: Generated Samples

**Purpose:** Show what proper outputs look like in realistic scenarios.

**Must Include:**
- Minimum 3 complete sample outputs
- Varied scenarios (different org types, situations)
- Full, production-ready outputs (not snippets)
- Annotations explaining why the output is good

**Quality Criteria:**
- Scenarios are realistic and specific
- Outputs are complete and usable as-is
- Quality matches what we want the model to produce
- Annotations highlight key decisions and quality markers

**Example Structure:**
```
## Generated Samples: [Topic]

### Sample 1

**Scenario:**
- Organization: [Type and description]
- Situation: [What's happening]
- Request: [What they asked for]

**Output:**
[Complete, production-ready output goes here]

**Annotations:**
- [Element]: [Why this is good]
- [Element]: [Why this is good]

### Sample 2
...
```

---

## Assembling into Training Format

The 5 sections are combined into a training example with this structure:

```
System Prompt
    ↓
Background Context (Sections 1-4 combined as reference material)
    ↓
User Request (realistic scenario)
    ↓
Assistant Response (demonstrates proper application)
    ↓
[Optional additional turns for multi-turn learning]
```

### JSONL Output Format

```jsonl
{
  "messages": [
    {
      "role": "system",
      "content": "[CommunityLLM system prompt with domain context]"
    },
    {
      "role": "user",
      "content": "[Background context from sections 1-4]\n\n---\n\n[User's specific request]"
    },
    {
      "role": "assistant",
      "content": "[High-quality response demonstrating proper knowledge application]"
    }
  ]
}
```

---

## Political Neutrality Requirements

**CommunityLLM must be usable by any organization.** All examples must be politically neutral:

- Focus on *processes* and *skills*, not political positions
- Use examples from diverse political orientations
- Avoid partisan language or assumptions
- Frame concepts universally (e.g., "building power" not "fighting the right")
- Test: Would this example work equally well for a conservative church group and a progressive union?

---

## 10 Dataset Categories

| # | Category | Description |
|---|----------|-------------|
| 1 | Community Organizing Foundations | Theory, campaigns, strategy, power analysis |
| 2 | Canvassing & Outreach | Scripts, deep canvassing, objection handling |
| 3 | Consensus & Decision-Making | Facilitation, meetings, conflict in groups |
| 4 | Mutual Aid & Solidarity | Networks, resource distribution, sustainability |
| 5 | Cooperation & Collective Ownership | Worker co-ops, housing, platform co-ops |
| 6 | Interpersonal Skills | NVC, active listening, conflict resolution |
| 7 | Peer Support / One World | Crisis response, mental health, substance use |
| 8 | Documentation & Knowledge Management | Meeting minutes, SOPs, grant writing |
| 9 | Leadership Development | Training design, onboarding, succession |
| 10 | Emergency & Resilience | Disaster response, community safety, digital security |

---

## Quality Checklist

Before submitting an example, verify:

- [ ] All 5 sections are complete and substantive
- [ ] Minimum example counts met in each section
- [ ] Templates use proper `{{variable}}` syntax
- [ ] Content is politically neutral
- [ ] Examples span multiple organization types
- [ ] Generated samples are production-ready quality
- [ ] Total token count is within budget (~65K max)
- [ ] JSON validates against schema
- [ ] Metadata is complete and accurate

---

## File Naming Convention

```
[category-number]-[category-name]/[subcategory]-[topic-slug].json

Examples:
08-knowledge-management/meeting-minutes-fundamentals.json
08-knowledge-management/grant-writing-basics.json
01-community-organizing/power-mapping-analysis.json
```

---

## Next Steps

1. Review this template structure
2. Start with Category 08 (Knowledge Management) as prototype
3. Create 5-10 manual examples following this structure
4. Validate against schema
5. Refine template based on learnings
6. Scale to other categories
