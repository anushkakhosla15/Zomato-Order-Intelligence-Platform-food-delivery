# Decisions and risks

## Threshold selection

Context: false negatives cost more than false positives. Decision: tune on out-of-fold cost. Consequence: contact volume depends on the saved threshold and cost assumptions.

## Unified features

Context: API and offline training must agree. Decision: save preprocessing with the model. Consequence: feature changes require a new release and offline/API parity checks.

## Logging

Context: raw inputs can link events to people. Decision: log predictions and timing without request payloads. Consequence: investigation relies on aggregate monitoring and generated test cases.

## Risk register

| Risk | Control |
| --- | --- |
| Synthetic-to-real shift | Validate performance on labelled production-like samples before deployment |
| High alert volume | Monitor flag share and route the highest band to staff |
| Unsupported advice | Ground replies in retrieved text and allow human escalation |
