# CommunityLLM Dataset Quality Criteria

## Overview

This document establishes the quality standards for CommunityLLM training examples. All examples—whether manually created or generated—must meet these criteria before inclusion in the final dataset.

---

## 1. Structural Completeness

### Required Elements

Every example must contain:

| Element | Requirement | Validation |
|---------|-------------|------------|
| Metadata | All required fields populated | Schema validation |
| Section 1: Foundational Knowledge | Definition + 3+ principles + 5+ key terms | Manual review |
| Section 2: Example Library | 3+ diverse examples | Count + diversity check |
| Section 3: Universal Templates | 1+ templates with variables | Template syntax check |
| Section 4: Context Writing | Audience considerations + situational factors | Completeness check |
| Section 5: Generated Samples | 2+ complete samples with annotations | Quality review |
| Conversation | System prompt + background context + 1+ turns | Schema validation |

### Token Budget

| Component | Minimum | Target | Maximum |
|-----------|---------|--------|---------|
| Foundational Knowledge | 1,000 | 5,000 | 10,000 |
| Example Library | 2,000 | 15,000 | 25,000 |
| Universal Templates | 1,000 | 10,000 | 15,000 |
| Context Writing | 500 | 5,000 | 10,000 |
| Generated Samples | 2,000 | 10,000 | 20,000 |
| Conversation | 500 | 2,000 | 5,000 |
| **Total** | **7,000** | **47,000** | **65,000** |

---

## 2. Content Quality

### 2.1 Accuracy

- [ ] Definitions are correct and widely accepted
- [ ] Principles reflect established best practices
- [ ] Examples are factually accurate (or clearly marked as illustrative)
- [ ] Templates follow functional patterns from real organizations
- [ ] No misleading or harmful guidance

### 2.2 Depth

- [ ] Foundational knowledge goes beyond surface definitions
- [ ] Theory connects to practical application
- [ ] Examples include enough detail to be instructive
- [ ] Templates are actually usable, not just illustrative
- [ ] Context guidance addresses real situational complexity

### 2.3 Clarity

- [ ] Writing is clear and accessible
- [ ] Jargon is defined when first used
- [ ] Structure is logical and navigable
- [ ] Examples are concrete, not abstract
- [ ] Action items and next steps are explicit

---

## 3. Diversity Requirements

### 3.1 Organization Type Coverage

Each example should reference or apply to multiple organization types:

- [ ] Nonprofits
- [ ] Worker cooperatives
- [ ] Housing cooperatives
- [ ] Mutual aid networks
- [ ] Labor unions
- [ ] Community groups
- [ ] Faith-based organizations
- [ ] Neighborhood associations
- [ ] Advocacy organizations

**Minimum:** 3 different organization types referenced per example

### 3.2 Scale Diversity

Examples should cover different organizational scales:

- [ ] Small/local (5-25 people)
- [ ] Medium (25-100 people)
- [ ] Large/regional (100+ people)

### 3.3 Context Diversity

Examples should span different contexts:

- [ ] Urban and rural settings
- [ ] Different resource levels (well-funded vs. bootstrap)
- [ ] Different organizational maturity (new vs. established)
- [ ] Different challenge types (growth, conflict, crisis, routine)

---

## 4. Political Neutrality

### 4.1 Neutrality Tests

Every example must pass these tests:

**The Opposite Organization Test:**
Would this content work equally well for organizations across the political spectrum? A progressive environmental group AND a conservative church group should both find the guidance useful.

**The Framing Test:**
Does the language assume a particular political orientation? Avoid:
- Partisan terminology
- Assumptions about members' political views
- Language that codes as left or right

**The Values Test:**
Focus on universal values like:
- Effective organizing
- Member participation
- Good governance
- Sustainability
- Transparency

Avoid framing that assumes contested political values.

### 4.2 Neutrality Checklist

- [ ] No partisan political references
- [ ] No assumptions about members' political beliefs
- [ ] Examples span political orientations
- [ ] Language is accessible across political contexts
- [ ] Focus on process and skill, not political goals
- [ ] "Building power" framed neutrally (any group can build power)

---

## 5. Template Quality

### 5.1 Variable Syntax

All templates must use consistent syntax:

```
{{variable_name}}  - Required variables
[[optional_text]]  - Optional sections
```

### 5.2 Variable Documentation

Each variable must have:
- [ ] Clear name (snake_case)
- [ ] Description of purpose
- [ ] 2+ example values
- [ ] Indication if required or optional

### 5.3 Template Usability

- [ ] Template is complete enough to use as-is
- [ ] Variables are clearly marked
- [ ] Structure follows logical flow
- [ ] Adaptations for different org types are specified

---

## 6. Generated Sample Quality

### 6.1 Scenario Realism

- [ ] Scenario describes a plausible real-world situation
- [ ] Organization type and context are specific
- [ ] Request is something someone would actually ask
- [ ] Complexity matches what CommunityLLM should handle

### 6.2 Output Quality

- [ ] Output is complete (not truncated or summarized)
- [ ] Output could be used as-is in real work
- [ ] Quality matches what we want the model to produce
- [ ] Tone is appropriate for the context
- [ ] Format is professional and functional

### 6.3 Annotations

- [ ] Key quality elements are annotated
- [ ] Annotations explain *why* choices are good
- [ ] Annotations are instructive for the model

---

## 7. Conversation Quality

### 7.1 User Turn Realism

- [ ] User message sounds like a real person
- [ ] Context and background feel authentic
- [ ] Request is specific enough to answer well
- [ ] Appropriate level of detail provided

### 7.2 Assistant Response Quality

- [ ] Response directly addresses the user's need
- [ ] Tone matches CommunityLLM persona (helpful, practical, knowledgeable)
- [ ] Response is appropriately comprehensive
- [ ] Actionable guidance is provided
- [ ] Format aids usability (headers, lists, templates as appropriate)

### 7.3 Multi-Turn Coherence

For multi-turn conversations:
- [ ] Each turn builds naturally on the previous
- [ ] Context is maintained across turns
- [ ] Follow-up questions are realistic
- [ ] Responses show appropriate memory of earlier discussion

---

## 8. Validation Process

### 8.1 Automated Checks

Run before manual review:

1. **Schema Validation**
   ```bash
   # Validate against JSON schema
   jsonschema -i example.json schema/example-schema.json
   ```

2. **Token Count**
   ```python
   # Check total tokens within budget
   import tiktoken
   enc = tiktoken.get_encoding("cl100k_base")
   tokens = len(enc.encode(json.dumps(example)))
   assert tokens <= 65000
   ```

3. **Template Syntax**
   ```python
   # Verify all {{variables}} are documented
   import re
   variables = re.findall(r'\{\{(\w+)\}\}', template_text)
   for var in variables:
       assert var in documented_variables
   ```

### 8.2 Manual Review Checklist

Each example requires sign-off on:

- [ ] Content accuracy verified
- [ ] Political neutrality confirmed
- [ ] Organization type diversity met (3+ types)
- [ ] Templates are usable
- [ ] Generated samples are high quality
- [ ] Conversation is realistic and helpful
- [ ] Metadata is complete and accurate

### 8.3 Review Workflow

```
Author creates example
        ↓
Automated validation (schema, tokens, syntax)
        ↓
Self-review against checklist
        ↓
Peer review (different person)
        ↓
Final approval
        ↓
Merge to examples/manual/
```

---

## 9. Common Issues and Solutions

### Issue: Generic Examples

**Problem:** Examples are too abstract ("a nonprofit organization did something good")

**Solution:** Add specific details—organization name (can be fictional), location type, size, specific context that makes the example vivid and instructive.

### Issue: Template Too Rigid

**Problem:** Template only works for one organization type

**Solution:** Add adaptation notes, more variables for customization, or split into multiple templates for different contexts.

### Issue: Political Leaning

**Problem:** Content assumes progressive/liberal context

**Solution:** Review language for coded terms. Add examples from diverse political contexts. Focus on process over politics.

### Issue: Shallow Guidance

**Problem:** Advice is obvious ("meetings should have agendas")

**Solution:** Go deeper—*why* does this matter, *how* do you actually do it, what are the common mistakes, what does excellent look like?

### Issue: Inconsistent Formatting

**Problem:** Different examples use different structures

**Solution:** Use master template as reference. Maintain consistent heading levels, list formats, template syntax.

---

## 10. Quality Metrics

### Target Metrics for Dataset

| Metric | Target |
|--------|--------|
| Schema validation pass rate | 100% |
| Political neutrality review pass rate | 100% |
| Organization type diversity (3+ per example) | 100% |
| Template usability rating (1-5) | 4.0+ average |
| Generated sample quality rating (1-5) | 4.0+ average |
| Peer review approval rate (first submission) | 80%+ |

### Per-Example Quality Score

Rate each dimension 1-5:

1. **Accuracy** - Is the content correct?
2. **Depth** - Does it go beyond surface level?
3. **Clarity** - Is it clearly written?
4. **Diversity** - Does it cover different contexts?
5. **Usability** - Can someone actually use this?
6. **Neutrality** - Is it politically neutral?

**Minimum passing score:** 4.0 average across all dimensions

---

## Appendix: Quick Reference Checklist

Copy this checklist for each example:

```markdown
## Example Quality Review: [example-id]

### Structural
- [ ] All 5 sections complete
- [ ] Token count within budget
- [ ] Schema validates

### Content
- [ ] Accurate and well-researched
- [ ] Appropriately deep
- [ ] Clearly written

### Diversity
- [ ] 3+ organization types
- [ ] Multiple scales covered
- [ ] Varied contexts

### Neutrality
- [ ] Passes opposite organization test
- [ ] No partisan language
- [ ] Universal framing

### Templates
- [ ] Proper {{variable}} syntax
- [ ] Variables documented
- [ ] Actually usable

### Samples
- [ ] Realistic scenarios
- [ ] Production-quality outputs
- [ ] Helpful annotations

### Conversation
- [ ] Realistic user turn
- [ ] High-quality response
- [ ] Appropriate tone

### Reviewer Sign-off
- Reviewed by: _______________
- Date: _______________
- Approved: [ ] Yes [ ] No - Revisions needed
```
