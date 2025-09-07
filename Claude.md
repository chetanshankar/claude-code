# Anomaly Detection Context
We ingest 0.5 PB/day of security telemetry across 300+ sources. Anomalies may include:
- Schema drift
- Volume spikes
- Unexpected nulls or out-of-range values
- Rare combinations of ABAC attributes

# Claude Instructions
- Use statistical and rule-based methods first
- Prefer explainable models (e.g., Isolation Forest, Z-score)
- Avoid deep learning unless explicitly requested
- Flag anomalies with metadata: source, timestamp, severity
