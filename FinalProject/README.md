# Adaptive Retrieval Optimization for Large Language Models

## Project Overview

CSC5300 - Advanced Algorithms | Final Capstone Project

Version: 0.1.0 | Phase: Week 14 - Chapter 13

This project investigates the performance and accuracy trade-offs between exact nearest-neighbor search, locality-sensitive hashing (LSH), and adaptive hybrid retrieval for AI systems.

The research focuses on the retrieval component of retrieval-augmented generation (RAG), rather than training or evaluating an entire language model.

## Research Question

Can an adaptive combination of randomized hashing and exact similarity search reduce retrieval latency and computational overhead while maintaining high retrieval recall?

## Current Implementation

The initial prototype includes:

- Reproducible synthetic dataset generation
- Compressed dataset storage and loading
- Vector normalization and cosine similarity
- Exact nearest-neighbor search
- Random hyperplane locality-sensitive hashing
- Multiple independent hash tables
- Deterministic result ranking
- Retrieval comparison and logging
- Automated correctness testing
- Preliminary performance benchmarking

Adaptive hybrid retrieval is planned for Week 15.

## Project Structure

```text
FinalProject/
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- similarity.py
|   |-- exact_search.py
|   |-- lsh_index.py
|   |-- main.py
|   `-- benchmark.py
|-- data/
|-- docs/
|   |-- proposal.pdf
|   `-- references.bib
|-- analysis/
|   `-- experiments.ipynb
|-- tests/
|   |-- test_data_loader.py
|   |-- test_similarity.py
|   `-- test_retrieval.py
|-- results/
|   |-- benchmark_environment.json
|   |-- initial_benchmark_comparison.png
|   `-- initial_benchmark_results.csv
`-- README.md
```

## Dependencies

- Python
- NumPy
- Matplotlib
- pytest

The prototype was developed using Python 3.14.5 on Windows. No GPU, paid API, or external language model is required for the initial prototype.

## Running the Prototype

Run the following commands from the repository root.

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the demonstration:

```powershell
python -m FinalProject.src.main
```

Run the automated tests:

```powershell
python -m pytest .\FinalProject\tests -q
```

Run the preliminary benchmarks:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

python -m FinalProject.src.benchmark
```

**Note:** Running the benchmark again overwrites the existing preliminary benchmark results. Runtime measurements may vary between executions.

## Automated Testing

The initial prototype passed all 105 automated tests.

| Test Category | Passed |
|---|---:|
| Data ingestion and storage | 22 |
| Vector similarity | 38 |
| Exact search | 19 |
| LSH retrieval | 26 |
| Total | 105 |

## Preliminary Experimental Results

The initial experiments used independently generated Gaussian vectors with 128 dimensions, 100 queries per dataset, three timing repetitions, and a fixed random seed of 42. LSH used eight hash tables and eight random hyperplanes per table.

| Documents | Exact Median (ms) | LSH Median (ms) | LSH Recall@5 | Candidate Reduction |
|---:|---:|---:|---:|---:|
| 100 | 0.03940 | 0.07035 | 7.0% | 96.24% |
| 1,000 | 0.08565 | 0.13320 | 9.6% | 96.59% |
| 5,000 | 0.17295 | 0.20175 | 11.2% | 96.66% |
| 10,000 | 0.20975 | 0.19495 | 13.0% | 96.71% |

The experiments produced 2,400 timed retrieval operations across both algorithms. LSH substantially reduced the number of document comparisons but achieved relatively low recall.

Exact search was faster at the three smaller dataset sizes. LSH achieved a lower median query latency at 10,000 documents in this preliminary run. These findings motivate the development of an adaptive retrieval strategy.

![Initial benchmark comparison](results/initial_benchmark_comparison.png)

## Experimental Limitations

- Synthetic vectors do not fully represent semantic embeddings used in production AI systems.
- Memory measurements estimate numeric index storage rather than total process memory.
- Index construction was timed once per dataset.
- Retrieval recall measures agreement with exact search, not human-judged semantic relevance.
- Preliminary results do not establish a universal performance advantage for either algorithm.

## Research Contribution

The proposed contribution is the design and evaluation of a query-adaptive retrieval policy that adjusts search effort according to candidate availability, similarity scores, and computational constraints.

The project does not claim to invent locality-sensitive hashing, multi-probe search, or candidate reranking. Instead, it investigates how established techniques can be combined into an effective adaptive strategy.

## Implementation Roadmap

### Week 14 - Chapter 13

- [x] Problem definition
- [x] Literature and systems review
- [x] Initial working prototype
- [x] Exact and approximate retrieval
- [x] Automated testing
- [x] Preliminary benchmarks
- [x] Experimental plan
- [x] Technical proposal

### Week 15 - Chapter 14

- [ ] Adaptive hybrid retrieval
- [ ] Multi-probe candidate expansion
- [ ] Confidence-based stopping criteria
- [ ] Exact search fallback
- [ ] Clustered synthetic datasets
- [ ] Real-world SciFact dataset
- [ ] Extended performance experiments

### Week 16 - Chapter 15

- [ ] Final experimental evaluation
- [ ] Algorithm comparison and analysis
- [ ] Final technical report
- [ ] Presentation
- [ ] Final demonstration

## Documentation

- [Technical Proposal](docs/proposal.pdf)
- [Research Bibliography](docs/references.bib)
- [Experimental Notebook](analysis/experiments.ipynb)
- [Benchmark Results](results/initial_benchmark_results.csv)
- [Benchmark Environment](results/benchmark_environment.json)

## Project Status

The initial prototype is operational and all 105 automated tests have passed. Full adaptive retrieval implementation and real-world dataset evaluation remain planned for subsequent project phases.
