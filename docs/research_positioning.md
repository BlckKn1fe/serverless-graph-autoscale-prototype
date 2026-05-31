# Research Positioning

## Relationship to the research field

This project is positioned at the intersection of cloud systems, serverless computing, intelligent resource orchestration, and predictive autoscaling. It reflects a research direction focused on making cloud infrastructure more adaptive by combining workload prediction, dependency modeling, and resource allocation logic.

The prototype is especially aligned with work on topology-aware autoscaling for serverless platforms. Instead of treating each function as an isolated time series, it represents serverless applications as dependency graphs in which upstream function activity can affect downstream demand.

## Practical relevance

Serverless computing is widely used for event-driven applications, APIs, microservice backends, data workflows, and bursty online services. In these settings, reactive scaling can create two operational problems:

1. Demand spikes may be detected only after latency or cold-start risk has already increased.
2. Conservative scaling can waste compute resources when future demand is overestimated.

A graph-aware predictor provides a practical research path for studying earlier demand signals. For example, if an upstream authentication, routing, or ingestion function begins to spike, dependent functions may also require additional capacity shortly afterward.

## Technical contribution demonstrated by the prototype

This repository demonstrates the ability to translate a cloud systems research idea into a reproducible implementation. It includes:

- Synthetic generation of serverless invocation traces.
- Construction of a directed function dependency graph.
- Local-history baseline modeling.
- Graph-aware predictive modeling using lightweight libraries.
- Temporal train-test evaluation.
- Forecasting and autoscaling-oriented metrics.
- Visual outputs for method comparison.
- Documentation of methodology, limitations, and future work.

The implementation is deliberately narrow enough to run on a laptop, but complete enough to show the full research workflow: problem formulation, data generation, feature engineering, baseline comparison, improved method, evaluation, visualization, and documentation.

## Appropriate interpretation

The project should be read as an applied research prototype, not a production cloud service. Its value lies in demonstrating a technically coherent method for studying dependency-aware autoscaling decisions under controlled conditions. It avoids claims about production deployment, commercial adoption, or guaranteed cost reduction.
