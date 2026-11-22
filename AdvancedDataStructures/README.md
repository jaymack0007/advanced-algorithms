\# Advanced Data Structures



Week 13 project for CSC5300 Advanced Algorithms.



This project implements advanced data structures for range queries, persistent versioning, succinct indexing, compressed sequence queries, and cache-oblivious computation.



\## Project Structure



```text

AdvancedDataStructures/

├── advds/

│   ├── applications/

│   │   ├── dna\_index.py

│   │   ├── range\_queries.py

│   │   └── version\_control.py

│   ├── benchmarks/

│   │   └── performance.py

│   ├── cache\_oblivious/

│   │   ├── layouts.py

│   │   └── matrix\_ops.py

│   ├── succinct/

│   │   ├── bit\_vector.py

│   │   ├── rank\_select.py

│   │   └── wavelet\_tree.py

│   └── trees/

│       ├── fenwick\_tree.py

│       ├── persistent\_tree.py

│       └── segment\_tree.py

├── docs/

│   └── chapter12\_report.md

├── examples/

│   └── demo.py

├── results/

├── tests/

└── setup.py

```



\## Implemented Data Structures



\### Segment Tree



Supports:



\- O(n) construction

\- Range sum queries

\- Range minimum queries

\- Range maximum queries

\- Lazy range-add updates

\- O(log n) queries and updates



\### Fenwick Tree



Supports:



\- Prefix sums

\- Range sums

\- Point additions

\- Point assignment updates

\- O(log n) queries and updates

\- O(n) storage



\### Persistent Segment Tree



Supports:



\- Immutable historical versions

\- Point updates

\- Range sum, minimum, and maximum queries

\- Branching from earlier versions

\- Structural sharing between versions



Only the nodes on the modified root-to-leaf path are recreated after an update.



\## Succinct Data Structures



\### BitVector



Stores fixed-length bit sequences using packed bytes.



\### RankSelect



Supports:



\- `rank1(i)`

\- `rank0(i)`

\- `select1(k)`

\- `select0(k)`



The implementation uses superblocks, blocks, and a byte-level popcount lookup table.



\### Wavelet Tree



Supports:



\- Sequence access

\- Symbol frequency

\- Rank queries

\- Range counting

\- Range frequencies

\- Range quantiles



The Wavelet Tree is also used as part of the DNA indexing application.



\## Cache-Oblivious Work



The project includes:



\- Standard matrix multiplication

\- Recursive cache-oblivious-style matrix multiplication

\- Standard matrix transpose

\- Recursive transpose

\- Heap-order binary tree layout

\- van Emde Boas tree layout

\- Simulated LRU cache-miss comparison



\## Applications



\### Range Query Engine



Combines:



\- Segment Tree

\- Fenwick Tree

\- Persistent Segment Tree



It supports fast current-state queries and historical time-travel queries.



\### Persistent Version Control



A small Git-like example using persistent trees.



It supports:



\- Commits

\- Historical snapshots

\- File modification

\- File deletion

\- Branching from earlier commits

\- Commit logs

\- Diffs

\- Parent history



\### DNA Index



Uses Wavelet Trees and rank/select bit vectors to support:



\- Nucleotide counts

\- Range counts

\- Nucleotide positions

\- k-th nucleotide queries

\- Exact pattern-frequency queries

\- GC-content calculation



\## Testing



Run the complete Week 13 test suite from the repository root:



```powershell

python -m pytest .\\AdvancedDataStructures\\tests -q

```



The completed project passes:



```text

239 passed

```



\## Example



Run the demonstration program with:



```powershell

python -m AdvancedDataStructures.examples.demo

```



The example demonstrates the range-query engine, Wavelet Tree, DNA index, and persistent version-control system.



\## Benchmarks



Run the complete benchmark suite with:



```powershell

python -m AdvancedDataStructures.advds.benchmarks.performance

```



A smaller validation run is available with:



```powershell

python -m AdvancedDataStructures.advds.benchmarks.performance --quick

```



Benchmark CSV files and plots are saved under:



```text

AdvancedDataStructures/results/

```



The benchmark suite compares:



\- Segment Tree vs Fenwick Tree

\- Persistent structural overhead

\- Rank/select vs direct scanning

\- Wavelet Tree storage and queries

\- Recursive vs naive matrix multiplication

\- Heap vs van Emde Boas cache locality



\## Report



The final project report is located at:



```text

AdvancedDataStructures/docs/chapter12\_report.md

```



The report discusses the implementations, applications, benchmark results, memory tradeoffs, and observed performance.
