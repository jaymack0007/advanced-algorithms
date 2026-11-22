\# Advanced Data Structures Report



\## Executive Summary



This project implemented and evaluated several advanced data structures used for efficient range queries, persistent storage, compressed indexing, and cache-aware computation. The work included a Segment Tree with lazy propagation, a Fenwick Tree, a persistent Segment Tree, packed BitVector storage with rank/select support, a Wavelet Tree, cache-oblivious matrix operations, and a van Emde Boas (vEB) tree layout. Three applications were also built: a range-query engine, a small persistent version-control system, and a DNA indexing tool. The final implementation passed 239 automated tests. Benchmark results showed that Fenwick Trees were consistently faster than Segment Trees for range sums and point updates, persistent trees achieved versioning through structural sharing, rank/select queries remained nearly constant as input size grew, and Wavelet Trees reduced routing storage for DNA to two bits per symbol. Cache-oblivious results were mixed in Python, but the vEB layout reduced simulated cache misses on larger trees.



\## Overview



The goal of the project was to move beyond basic arrays, lists, and ordinary binary trees by implementing structures designed for specialized workloads. The project focused on four areas: efficient range queries, immutable version history, succinct sequence indexing, and memory locality. Each implementation was tested independently and then used in small applications to demonstrate where the structures can be useful in practice. Benchmarking was performed with deterministic input generation and repeated timing runs so the final comparisons were based on measured behavior rather than theoretical complexity alone.



\## Advanced Tree Structures for Range Queries



The Segment Tree and Fenwick Tree solve similar problems but make different tradeoffs. The Segment Tree was implemented to support range sum, minimum, and maximum queries. It also supports lazy range addition so a range can be updated without visiting every element. Building the tree takes O(n) time, while queries and updates take O(log n). Because each node stores multiple aggregate values, the Segment Tree is flexible but has more overhead.



The Fenwick Tree, also called a Binary Indexed Tree, stores partial sums in a compact array. It supports point updates and prefix sums in O(log n), and a range sum is calculated by subtracting two prefix sums. It uses O(n) space and has a smaller constant factor than the Segment Tree.


The benchmark results reflected this difference. Across the tested input sizes, the Fenwick Tree was consistently faster than the Segment Tree for range-sum queries and point updates. At the largest input size of 25,000 elements, Fenwick operations remained in the low-single-digit microsecond range while the Segment Tree required several times longer. The Segment Tree is still preferable when minimum, maximum, or lazy range updates are required, but the Fenwick Tree is a strong choice for sum-focused workloads.




\## Persistence and Structural Sharing



The persistent Segment Tree was designed so every update creates a new version while previous versions remain accessible. Instead of copying the entire tree, only the nodes on the path from the root to the changed leaf are recreated. Unchanged subtrees are reused by reference, producing a directed acyclic graph of shared nodes.



The benchmark demonstrated the expected logarithmic overhead. With arrays of size 256, each update created about 9 new nodes. At sizes 1,024, 4,096, and 16,384, the average increased to 11, 13, and 15 nodes per update. This matches the height growth of a balanced binary tree. The structural-sharing approach was also much smaller than storing a full array copy for every version. For the 16,384-element case with 501 total versions, the benchmark counted 40,267 unique persistent nodes, compared with more than 8.2 million value slots that would be needed by full copies.



This feature was used in two applications. The range-query engine can retrieve historical sums, minima, maxima, and individual values. The version-control prototype assigns each file a stable slot and stores a numeric content ID in the persistent tree. Each commit points to a tree version, allowing old snapshots, branching, deletion, and diff operations without copying every file state.



\## Succinct and Compressed Structures



The BitVector stores bits in packed bytes rather than as individual Python integers. On top of this representation, the RankSelect structure uses superblocks, blocks, and a 256-entry byte popcount lookup table. The public `rank1(i)` operation returns the number of one bits through position i, while `select1(k)` returns the position of the k-th one bit.

The benchmark showed why preprocessing is useful. Indexed rank and select operations stayed relatively stable as the bit vector grew, while the direct scanning methods became increasingly expensive. At 50,000 bits, indexed rank still completed in only a few microseconds per query, while the naive prefix scan had grown to tens of microseconds. The difference was even larger for select, where the indexed method remained below one microsecond while scanning required well over one millisecond per query. This demonstrates the benefit of trading preprocessing and metadata for fast repeated queries.


The Wavelet Tree builds on rank/select to support symbol frequency, range counting, access, and range quantile queries. For DNA data using the alphabet A, C, G, and T, each internal split can be represented by one bit, and the complete tree uses two routing bits per symbol. In the benchmark, a 50,000-character DNA string required 100,000 Wavelet routing bits, compared with 400,000 bits for an 8-bit-per-character text baseline. This 25 percent ratio refers only to routing bits and does not include Python object overhead or rank/select directories.


Wavelet range queries were slower than Python's built-in string counting in this implementation across the tested sizes. The Wavelet query time stayed comparatively stable as the sequence grew, while the cost of direct string counting increased with larger ranges, but the optimized built-in operation was still faster at the largest tested input. This does not make the Wavelet Tree unnecessary because it supports a wider set of indexed operations, including range quantiles, but it shows that Python's optimized built-in string routines are difficult to beat for a single counting operation.



\## Cache-Oblivious Design




## Cache-Oblivious Design

The cache-oblivious section included recursive matrix multiplication, recursive transpose, and a van Emde Boas layout for perfect binary trees. Cache-oblivious algorithms try to improve memory locality without hard-coding a specific cache size. The recursive matrix multiplication repeatedly divides the largest active dimension until reaching a small base case.

The matrix timing results were mixed. The recursive implementation was slightly faster than the naive version at one tested size, but it was slower at the other tested dimensions. This suggests that improved locality can sometimes help, but Python recursion and interpreter overhead can easily outweigh that benefit. Therefore, the project does not claim a universal speedup for the recursive implementation. The results instead demonstrate that asymptotic or locality advantages must still be evaluated in the context of the implementation language and workload.

The vEB layout produced a more consistent locality benefit in the simulated cache model. At 63 nodes, cache misses fell from 18 with ordinary heap layout to 16 with vEB layout. At 127, 255, and 511 nodes, vEB also produced fewer misses. The reduction became modest at larger sizes under the selected block size and cache capacity, but the layout consistently preserved or improved locality after the smallest test.


\## Applications



The RangeQueryEngine combines the Segment Tree, Fenwick Tree, and persistent Segment Tree. Current sum queries can use either the Fenwick or Segment implementation, while minimum and maximum queries use the Segment Tree. Every point update also creates a persistent version, which allows time-travel queries.



The PersistentVersionControl application demonstrates how structural sharing can support version history. Files are mapped to stable slots, contents are mapped to reusable numeric IDs, and commits point to persistent-tree versions. The system supports snapshots, branching from an older commit, file deletion, commit logs, and diffs.



The DNAIndex application combines a Wavelet Tree with one rank/select mask per nucleotide. It supports nucleotide counts over ranges, nucleotide positions, k-th nucleotide queries, GC-content calculations, and exact pattern-frequency queries. Rank/select is used to identify candidate starting positions for a pattern, while the complete substring is verified against the stored sequence.



\## Benchmark Analysis and Final Evaluation



The project results show that no single advanced data structure is best for every problem. Fenwick Trees are compact and fast for cumulative sums. Segment Trees provide more flexible aggregates and lazy updates. Persistent trees add version history with logarithmic structural overhead instead of full copying. Rank/select directories trade preprocessing and metadata for fast indexed bit queries, while Wavelet Trees organize those operations into a compressed sequence index. Cache-oblivious designs focus on locality, but language-level overhead can strongly influence observed timing.



The implementation also emphasizes correctness. The final Week 13 suite contained 239 tests covering ordinary cases, invalid inputs, randomized comparisons against simple reference implementations, persistent structural sharing, historical versions, matrix correctness, range quantiles, cache simulation, and application behavior. Overall, the project demonstrates how theoretical data-structure properties translate into practical engineering tradeoffs involving query speed, update flexibility, memory sharing, compression, and locality.



\## References



Amakobe, M. (2025). \*Advanced algorithms: Concepts, complexity, and applied projects\*. Course-created text.
