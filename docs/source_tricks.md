# Techniques read from source code

Written by a model that read the files named, and checked against them by a second call (`tools/build_from_source.py`). The descriptions are the model's; the code is its authors':

- Brotli: https://github.com/google/brotli at commit 717514a67b3f (MIT licence)
- libjxl: https://github.com/libjxl/libjxl at commit 00f73b0d59f8 (BSD-3-Clause licence)

## Brotli: building prefix codes

### Two-queue Huffman merge with sentinel slots

`c/enc/entropy_encode.c: BrotliCreateHuffmanTree`. Building a Huffman tree normally needs a priority queue. Here the leaves are sorted once, and new parents come out in nondecreasing order, so two queues in one array are enough. UINT32_MAX sentinels remove the bounds checks. The trap is that the sum of all counts must stay below the sentinel value.

```text
Problem: you want Huffman depths for a histogram without allocating anything and without a heap. Guarantee: an optimal (unlimited-depth) Huffman tree in one flat array of 2n+1 HuffmanTree nodes. Each node is {uint32 total_count_, int16 index_left_, int16 index_right_or_value_}. A leaf has index_left_ = -1 and keeps its symbol in index_right_or_value_.

Steps. (1) Scan the histogram from the highest index to the lowest. Every nonzero count becomes a leaf in tree[0..n). Zero counts get no node, so absent symbols keep depth 0. (2) If n == 1, set that symbol's depth to 1 and stop. Brotli needs a real code even for a single symbol. (3) Sort the leaves by ascending count. (4) Put sentinels with count UINT32_MAX at tree[n] and tree[n+1]. (5) Let i be the head of the leaf queue (starting at 0) and j the head of the parent queue (starting at n+1). Do n-1 merges. Each merge takes the smaller of tree[i] and tree[j] twice, preferring the leaf on ties (the test is <=). It writes the parent into slot 2n-k, which is the slot that currently holds the trailing sentinel, and then writes a new sentinel just after it. The root ends up at 2n-1, and BrotliSetDepth walks the tree from there.

Invariants. Parents are created in nondecreasing order of weight, because each one is the sum of the two smallest remaining items. That is why a FIFO queue over [n+1, ...) is enough. tree[n] is never overwritten, so the leaf queue sees an infinite weight once it is exhausted. The parent queue always ends in a sentinel slot, so it does too. Neither head can move past its sentinel during the n-1 merges.

Cost: one sort, then O(n) merging with two comparisons per step and no branches for empty queues. Memory is 2n+1 nodes supplied by the caller (the header documents "at least 2 * length + 1").

Reuse it whenever weights can be sorted up front: Huffman, package-merge preprocessing, or any optimal merge pattern. Do not reuse it if weights change dynamically.

Pitfalls. The array must have room for 2n+1 nodes, not 2n-1. Sums can overflow: the sentinel only works if every real total is strictly below UINT32_MAX, so the total histogram mass must stay below 2^32. Node indices are int16, so the alphabet must stay well below 16K symbols. If you use < instead of <= on ties, you still get a valid tree, but it is a different tree, and it tends to be deeper because parents are merged before leaves. Do not forget the n == 1 special case: with zero merges, the root index 2n-1 would be the leaf itself and its depth would come out as 0.
```

### Depth limit by doubling a count floor and retrying

`c/enc/entropy_encode.c: BrotliCreateHuffmanTree (count_limit loop)`. Huffman codes must fit a maximum depth: 15 for symbols, 5 for the code-length code. The builder raises every nonzero count to a floor, count_limit, and rebuilds, doubling the floor until the depth walk succeeds. The trap is that the result is not optimal, only good enough in practice.

```text
Problem: plain Huffman trees can get as deep as the Fibonacci-like growth of the counts allows. Brotli allows at most 15 bits for symbol codes. Callers also ask for 14 (the fast path and half of the command histogram in compress_fragment) and 5 (the code-length alphabet). Package-merge or Katajainen's algorithm gives an optimal length-limited code. Brotli takes a cheaper heuristic instead.

How it works. The outer loop runs for count_limit = 1, 2, 4, ... On each pass the leaves are rebuilt from the original histogram with count = max(data[i], count_limit), but only for data[i] != 0, so a zero never becomes a symbol. The tree is built as usual. BrotliSetDepth is then called with tree_limit. It returns false as soon as any leaf would exceed the limit, and the loop then doubles the floor and starts again from scratch. Raising the small counts flattens the bottom of the tree, where the rare symbols sit. In the limit every count is equal and the tree is balanced with depth ceil(log2 n). So the loop terminates as long as n <= 2^limit (18 code-length symbols fit easily in 5 bits, for example).

Why it is acceptable. The comment notes that for blocks under 64 KB a second iteration is never needed, so in practice this is one tree build. It also says that if the retry path mattered, the Katajainen algorithm would be better. The fast builder in brotli_bit_stream.c (BrotliBuildAndStoreHuffmanTreeFast) uses exactly the same loop with a fixed limit of 14. There, BROTLI_PREDICT_TRUE marks the case where a count is already at or above the floor as the likely branch.

Cost: each failed attempt repeats the sort and the merge, which is O(n log n) per attempt and O(log(max count)) attempts in the worst case. Depths written by a failed attempt are simply overwritten by the next one.

Reuse this when depth violations are rare and simplicity matters more than the last fraction of a percent. Examples are format encoders with a small alphabet and moderate block sizes. Do not use it when you need optimal limited codes or when inputs routinely have huge skew. Package-merge is then both better and predictable.

Pitfalls. Never apply the floor to zero counts: that would create codes for symbols that do not exist and waste code space. Rebuild the leaves from the original data on every pass, not from the already-floored values. Make sure the depth checker aborts instead of writing past its stack. Do not let count_limit overflow; that cannot happen with realistic block sizes, but it should be stated as an assumption.
```

### Iterative tree depth walk with per-level pending slots

`c/enc/entropy_encode.c: BrotliSetDepth`. Assigning depths needs a tree traversal, and recursion has no bound on stack use. A 16-entry array holds the right child still to be visited at each level, and the walk returns false the moment the depth exceeds the limit. The trap is that leaves are recognised by a negative left index.

```text
Problem: walk the Huffman tree from the root, write each leaf's depth into depth[symbol], and detect a depth-limit violation as early as possible without recursion. Guarantee: the stack has a fixed size of 16, the walk is O(nodes), and it stops at the first level that is too deep.

How it works. stack[level] holds the index of the right child that still has to be visited at that level, or -1 if there is none. level starts at 0 with stack[0] = -1, and p is the root. Loop: if pool[p] is internal (index_left_ >= 0), increment level. If level > max_depth, return false. Otherwise store the right child in stack[level] and move to the left child. If pool[p] is a leaf, write depth[pool[p].index_right_or_value_] = level. To backtrack, decrement level while stack[level] == -1. If level drops below 0, every node has been visited, so return true. Otherwise take p = stack[level], set the slot back to -1, and continue. The right child stays on the same level as its left sibling, so the level is not changed at that point. That is why one slot per level is enough: at any moment there is at most one pending right subtree per depth along the current path.

Invariants. max_depth <= 15 is DCHECKed. Because the overflow test runs before the write to stack[level], index 16 is never touched. A leaf's symbol is stored in the same field an internal node uses for its right child. Callers handle the single-leaf tree separately (BrotliCreateHuffmanTree sets depth 1), because the walk would report depth 0 for a root that is a leaf.

Cost: each node is visited once, plus O(depth) work for backtracking. There is no heap, no recursion and no parent pointers.

Reuse it for any binary tree stored in an index array where you need depths or code lengths with a hard cap, for example DEFLATE, JPEG, or a custom entropy coder. Returning a boolean makes it work as a verifier inside a retry loop.

Pitfalls. Checking the limit after writing to the stack causes an out-of-bounds write when max_depth equals the array size minus one. Pushing the right child at level+1 instead of level gives the wrong depths. Forgetting to reset the slot to -1 makes the walk revisit subtrees forever. On failure, depth[] is partially written, so callers must treat it as garbage, which the retry loop does by overwriting it. A real stack is not needed here, because Huffman trees are full binary trees with exactly one right child per internal node.
```

### Size-adaptive sort: insertion sort, then Shell sort with gap subsets

`c/enc/entropy_encode.h: SortHuffmanTreeItems, kBrotliShellGaps`. Sorting Huffman leaves of small alphabets with a general qsort costs too much. The code uses insertion sort below 13 items, and above that Shell sort with fixed gaps {132,57,23,10,4,1}, skipping the large gaps for n<57. The trap is that Shell sort is unstable, so ties need an explicit order.

```text
Problem: the Huffman builders sort between 2 and about 704 leaf nodes, and they do it very often (per block type and per context). A comparison-based library sort adds call overhead and indirect comparisons. Guarantee: an in-place ascending sort with an inlined comparator, tuned for these alphabet sizes.

How it works. SortHuffmanTreeItems is a static inline function that takes the comparator as a function pointer, so the compiler can specialize each call. For n < 13 it runs insertion sort. It holds the element in a temporary and shifts larger items right. The unsigned index loop ends with "if (!j--) break;", which stops at j == 0 without the index wrapping around. For n >= 13 it runs Shell sort over the fixed gap table kBrotliShellGaps = {132, 57, 23, 10, 4, 1}. When n < 57, the loop starts at gap index 2 (gap 23), because larger gaps would do little or nothing. For 57 <= n <= 132 the gap 132 pass simply runs zero iterations. The last gap is always 1, so the final pass is a plain insertion sort over nearly sorted data.

Ordering and determinism. The main builder's comparator sorts by total_count_ and breaks ties by preferring the larger symbol index (v0->index_right_or_value_ > v1->index_right_or_value_). Leaves are inserted from the highest index down, so this tie rule agrees with insertion order. More importantly, it makes the result independent of whether the sort is stable. The fast builder in brotli_bit_stream.c uses a comparator that looks at the count only. Its output is still deterministic, but for 13 or more items the tie order depends on the Shell sort's movements, so the two builders can assign different depths to the same histogram.

Cost: insertion sort is O(n^2), but tiny constants make it the fastest choice for n < 13. Shell sort with this gap sequence runs in roughly O(n^1.3) for the sizes in question, uses no extra memory, and has a predictable code path.

Reuse this for small, bounded-size sorts in hot paths, such as per-block histograms or small priority lists, where qsort's generality costs more than it saves. Pick the gaps for the sizes you actually see.

Pitfalls. Writing the insertion loop with a signed index cast, or as while (j >= 0) on a size_t, causes underflow bugs. Assuming stability with Shell sort is a mistake: put the tie-break into the comparator if reproducible output matters, for example in golden tests or when comparing encoders. Using a strict comparator is required, since returning true on equality breaks insertion sort's termination order.
```

### Canonical code assignment from depths alone

`c/enc/entropy_encode.c: BrotliConvertBitDepthsToSymbols`. A Huffman code has to be rebuilt identically by the decoder from the transmitted lengths. Count the symbols at each depth, compute the first code of each length, then hand out codes in increasing symbol order. The trap is that depth 0 means the symbol is absent and must be excluded from the counts.

```text
Problem: the bitstream sends only code lengths. The encoder therefore has to derive the actual bit patterns with the same deterministic rule the decoder uses, and the shape of the tree it built must not matter. Guarantee: a prefix-free canonical code in which, within each length, codes increase with symbol index, and shorter codes numerically precede longer ones.

How it works. (1) bl_count[d] counts the symbols with depth d. The table has 16 entries because depths are 0..15. (2) bl_count[0] is forced to 0, so absent symbols do not take code space. (3) next_code[0] = 0, and for each length i from 1 to 15: code = (code + bl_count[i-1]) << 1; next_code[i] = code. This is the DEFLATE rule: the first code of length i follows the last code of length i-1 and gets one more bit. (4) Iterate over the symbols in index order. Each symbol with a nonzero depth gets next_code[depth], which is then incremented. Brotli bit-reverses the value before storing it, because its bit writer is LSB-first (see BrotliReverseBits).

Invariants. The depths must satisfy Kraft's inequality, which they do because they come from a full binary tree. Otherwise the codes overflow their length and collide. Each code value is below 2^depth and fits in uint16 because depth <= 15. The order is "by length, then by symbol index", so the decoder only needs the length array.

Cost: two linear passes over the alphabet and one pass over 16 lengths.

Reuse it in any Huffman encoder whose format sends lengths only (DEFLATE, Brotli, JPEG's per-length counts, custom formats). It also lets you change the tree builder, for example to a heuristic or a length-limited one, without touching the decoder.

Pitfalls. Forgetting bl_count[0] = 0 shifts every code by the number of unused symbols. Iterating the symbols in a different order from the decoder silently breaks decoding. Building codes from the tree instead of from the lengths gives a valid but non-canonical code that the decoder will not reproduce. Writing codes MSB-first into an LSB-first bit writer without reversing them also breaks decoding. If the depths come from user input, for example in a re-encoder, check Kraft's inequality first.
```

### Bit reversal with a nibble lookup table and a final shift

`c/enc/entropy_encode.c: BrotliReverseBits`. Canonical Huffman codes are defined MSB-first, but Brotli writes bits LSB-first, so each code must be reversed once. A 16-entry table reverses whole nibbles, and a final right shift by (-num_bits)&3 removes the padding. The trap is reversing to a fixed width instead of the code's own length.

```text
Problem: Brotli's BrotliWriteBits places the first bit of a code at the lowest free bit position. Huffman codes are defined starting from the most significant bit. If you reverse each code once when building the table, every later emit is a single masked write with no per-symbol work. Guarantee: the returned value holds the low num_bits bits of the input in reverse order, and nothing above them.

How it works. kLut[16] holds the 4-bit reversal of 0..15 (0x0, 0x8, 0x4, 0xC, ...). retval starts as kLut[bits & 0xF]. For every further group of 4 bits (i = 4, 8, ... while i < num_bits), shift retval left by 4, shift bits right by 4, and OR in kLut[bits & 0xF]. The input's lowest nibble ends up, reversed, in the highest positions. That gives a reversal over 4*ceil(num_bits/4) bits. The final step, retval >>= (0 - num_bits) & 3, drops the extra low-order padding bits: for num_bits = 5 it reverses 8 bits and shifts right by 3. Because size_t arithmetic is unsigned, (0 - num_bits) & 3 is the amount needed to round num_bits up to a multiple of 4.

Invariant: input bits above num_bits must be zero, or they would shift into the result. Codes from BrotliConvertBitDepthsToSymbols are always below 2^depth, so this holds. num_bits is between 1 and 15, which needs at most 4 lookups.

Cost: at most 4 table lookups, shifts and ORs per symbol, done once per code table and not per emitted symbol. The table is 16 entries, marked BROTLI_MODEL("small").

Reuse it in any encoder that has an LSB-first bit writer and canonical MSB-first codes (DEFLATE encoders do the same). It is also useful when you need a variable-width reversal without a 64K table. The static precomputed tables in entropy_encode_static.h, such as kStaticCommandCodeBits = {0, 256, 128, 384, ...}, already store reversed codes. They show the same convention applied at generation time.

Pitfalls. Reversing to a fixed 16 bits and forgetting to shift down by 16 - num_bits leaves the code in the wrong position. Computing the shift as 4 - num_bits % 4 gives 4 instead of 0 when num_bits is a multiple of 4. Reversing at emit time instead of at table-build time wastes work in the hot loop. Mixing reversed and unreversed tables (static ones are pre-reversed) produces corrupt output that is very hard to debug.
```

### Run-length coding code lengths with chained repeat codes

`c/enc/entropy_encode.c: BrotliWriteHuffmanTree, BrotliWriteHuffmanTreeRepetitions, BrotliWriteHuffmanTreeRepetitionsZeros, DecideOverRleUse`. The code-length array is sent with symbol 16 (repeat the previous nonzero length) and symbol 17 (repeat zero). Consecutive repeat codes multiply, so a run becomes base-4 or base-8 digits emitted in reverse. The traps are runs of exactly 7 or 11, which cost less written another way.

```text
Problem: a 256- to 704-entry depth array is mostly runs, and storing it compactly matters for small blocks. Brotli's code-length alphabet has literals 0..15, symbol 16 (repeat the previous nonzero length, 2 extra bits, 3..6) and symbol 17 (repeat zero, 3 extra bits, 3..10). Consecutive identical repeat codes combine: each new one multiplies the run accumulated so far by 4 or 8 before adding its own value. Guarantee: any run length can be encoded with a logarithmic number of codes.

How it works. BrotliWriteHuffmanTree first drops trailing zero depths, since the decoder pads them. For alphabets with more than 50 symbols, DecideOverRleUse scans the runs. It sums the lengths of zero runs of 3 or more and of nonzero runs of 4 or more, and keeps a count of each starting at 1. It enables RLE for a class only if total > 2 * count, that is, if the runs pay off on average. Otherwise each depth is processed one at a time. For a nonzero run: if the value differs from previous_value (which starts at 8, BROTLI_INITIAL_REPEATED_CODE_LENGTH), emit it literally and decrement reps, since symbol 16 can only repeat what came before. A remaining run of exactly 7 gets one more literal, because 1 literal plus 16(+3) costs less than two chained 16s. Fewer than 3 remaining means literals. Otherwise subtract 3, then loop: emit 16 with extra = reps & 3, shift reps right by 2, stop if it is zero, else decrement and continue. Finally reverse the emitted slice (both the codes and the extra-bit arrays) so the most significant digit comes first. Zeros work the same way with 17, base 8 (& 7, >> 3), a special case for 11, and no update of previous_value. Zero runs do not need a preceding literal.

The resulting sequence is then Huffman coded itself. BrotliStoreHuffmanTree builds a depth-5 code over the 18 code-length symbols and sends those lengths in the fixed kStorageOrder. Trailing zeros are dropped when more than one symbol is used, and the first 2 or 3 entries can be skipped through a 2-bit field. If only one symbol is used, its depth is set to 0 before the main sequence is emitted, so it costs 0 bits each.

Cost: linear in the alphabet size. The output arrays need at most one entry per symbol.

Pitfalls. Emitting the digits least significant first without reversing them. Letting zero runs update previous_value. Forgetting that a repeat must be preceded by the value it repeats. Missing the 7 and 11 cases, which still decode correctly but waste bits.
```

### Smoothing histograms so code lengths compress with RLE

`c/enc/entropy_encode.c: BrotliOptimizeHuffmanCountsForRle`. Noisy counts give jagged depth arrays that run-length coding handles poorly. Before building the code, stretches of similar counts are replaced by their rounded average and isolated zero holes are filled. The trap is to never zero out a symbol that occurs in the data.

```text
Problem: an optimal Huffman code for the exact counts can cost more in total once its header is included. Neighbouring symbols with nearly equal counts get slightly different depths, and that breaks the runs the header's RLE relies on. metablock.c calls this function on the literal, command and distance histograms before building codes. Guarantee: the counts are changed so that depth runs become longer, while every symbol with a nonzero count keeps a nonzero count.

How it works. (1) Bail out early. Return if fewer than 16 counts are nonzero. Trim trailing zeros. Return if fewer than 5 nonzero counts remain. (2) If the smallest nonzero count is below 4 and there are fewer than 6 zeros, set every isolated zero between two nonzeros to 1. Then return if there are fewer than 28 nonzeros. (3) Mark existing good runs in good_for_rle: runs of 5 or more equal zeros, or 7 or more equal nonzero values. These must not be disturbed. (4) Scan with a running stride. limit is a 24.8 fixed-point target, initially 256 * (c0 + c1 + c2) / 3 + 420. A position ends the current stride if it is past the end, lies in a good run or right after one, or has 256*count outside [limit - 1240, limit + 1240). That range check is one unsigned comparison: (256*c - limit + 1240) >= 2*1240, relying on wrap-around. When a stride ends with at least 4 members, or at least 3 when all are zero, every member is set to the rounded average (sum + stride/2) / stride. The minimum is 1, except that an all-zero stride stays 0. Then the stride is reset, with limit taken from the next three counts. While a stride grows, limit tracks its running average, with a +120 bonus at length 4 that makes it a bit easier to extend.

Cost: a few linear passes and a caller-provided byte buffer the size of the histogram. The resulting code is slightly worse for the data but cheaper to describe.

Reuse it for any length-only Huffman header with run-length coding (DEFLATE's code-length coding benefits the same way), especially for small blocks where header bits are a large share of the output. It is pointless for static codes or tiny alphabets, which is why the early exits exist.

Pitfalls. Rounding a small average down to 0 makes a present symbol unencodable, so the clamp to at least 1 is essential. Overwriting counts[i] while it starts the next stride: the code writes positions i-1 back to i-stride. The unsigned range trick needs unsigned arithmetic. Applying the smoothing after the code is built makes it useless; it has to modify the histogram.
```

### Simple prefix code path for at most four symbols

`c/enc/brotli_bit_stream.c: BuildAndStoreHuffmanTree, StoreSimpleHuffmanTree`. Sending a full code-length table for a 1- to 4-symbol alphabet wastes header bits. The encoder writes the symbol values directly, sorted by depth, plus a tree-shape bit for four symbols. The trap is that a single symbol must get depth 0 so encoding it costs nothing.

```text
Problem: many histograms, such as block types, distances in short blocks, or per-context literals, have only a handful of distinct symbols. Brotli has a "simple" code format where the header lists the symbols and implies the code lengths. Guarantee: very small headers, and emitting a symbol is free when there is only one.

How it works. BuildAndStoreHuffmanTree scans the histogram, keeps the first four nonzero indices in s4[4], and stops counting once the count goes past 4. max_bits = ceil(log2(alphabet_size)), computed by shifting alphabet_size - 1 right until it is zero, is the width used to write each symbol value. If count <= 1, it writes 4 bits with value 1 (simple-code marker plus NSYM-1 = 0) and the symbol in max_bits. It then sets depth[s] = 0 and bits[s] = 0, so the data stream spends zero bits each time this symbol occurs. Otherwise it builds a real depth-15 Huffman tree and canonical codes. If count <= 4, StoreSimpleHuffmanTree writes 2 bits (value 1), 2 bits NSYM-1, and then the symbols sorted by depth with a small exchange sort, shortest code first. For four symbols it adds one tree-select bit: 1 if the first symbol has depth 1, meaning the shape {1,2,3,3}, and 0 for {2,2,2,2}. Two and three symbols have only one possible shape each ({1,1} and {1,2,2}), so no bit is needed. More than four symbols take the full RLE header path. BrotliBuildAndStoreHuffmanTreeFast does the same, but it finds the extent of the histogram by subtracting counts from histogram_total until it reaches zero, so it never scans the zero tail.

Invariants. The sorted symbol order must agree with the canonical assignment the decoder derives, which is why the symbols are ordered by depth and the codes come from BrotliConvertBitDepthsToSymbols. max_bits must match the alphabet size the decoder expects.

Cost: a constant-size header of a few bits plus at most 4*max_bits.

Reuse it in any format that has (or that you design with) a degenerate-code escape: single-symbol streams and tiny alphabets are very common in real data. Checking for the one-symbol case before building a tree also avoids the special case in the tree builder.

Pitfalls. Giving the lone symbol depth 1 wastes one bit per occurrence and does not match the format. Writing the symbols in index order instead of depth order breaks decoding. Using the histogram length instead of the alphabet size to compute max_bits gives the wrong field width. If there are zero symbols, the code still writes s4[0] = 0, so the caller has to accept that.
```

### Precomputed static codes and code+extra-bit tables for one-pass encoding

`c/enc/entropy_encode_static.h: kStaticCommandCodeDepth/Bits, kZeroRepsBits/Depth, StoreStaticCommandHuffmanTree; c/enc/brotli_bit_stream.c: BrotliBuildAndStoreHuffmanTreeFast`. The fast encoder cannot spend time optimizing headers. It ships pre-reversed fixed codes, writes their headers as constant bit blobs, and uses tables giving the whole symbol-plus-extra-bits sequence for any run length. The trap is that every constant has to be regenerated whenever the format or the table changes.

```text
Problem: for one-pass compression (compress_fragment, BrotliStoreMetaBlockFast) the time spent building and serializing optimal codes matters more than a few header bits. Guarantee: headers are emitted with one or a few bit writes, and code-length runs cost one table lookup each.

What is precomputed. (1) Fixed symbol codes. kStaticCommandCodeDepth assigns 9 or 11 bits to the 704 command symbols, and kStaticDistanceCodeDepth uses 6 bits for 64 distance symbols. The matching *Bits tables already hold bit-reversed canonical codes (0, 256, 128, 384, ... is the 9-bit reversal of 0, 1, 2, 3). When a meta-block has at most 128 commands, BrotliStoreMetaBlockFast builds only the literal code and uses these static command and distance codes. (2) Their headers as literal bit strings. StoreStaticCommandHuffmanTree writes a 56-bit constant and then 3 zero bits. StoreStaticDistanceHuffmanTree writes 28 bits (0x0369DC03). These are the exact serialized code-length descriptions. (3) A fixed code-length code. For a dynamic code, BrotliBuildAndStoreHuffmanTreeFast does not build the depth-5 code-length tree. It writes StoreStaticCodeLengthCode (a 40-bit constant) and then uses kCodeLengthDepth/kCodeLengthBits, where most lengths get 4 bits and 13 and 14 get 5. (4) Fused run encoders. kZeroRepsBits[r]/kZeroRepsDepth[r] give, for a zero run of length r, the full concatenated bit string (any literal zeros, the chained 17 codes and their 3-bit extras) and its total length, up to 28 bits. kNonZeroRepsBits/Depth do the same for r-3 repeats with code 16. The RLE loop is then: find the run, write the literal if the value changed, then emit with one BrotliWriteBits call. That builder also uses a depth limit of 14 rather than 15, with the same floor-doubling retry.

Cost: a few kilobytes of read-only tables marked BROTLI_MODEL("small"), and zero runtime work for static headers. The compression loss is small for short blocks, where adaptive headers would cost relatively more anyway.

Reuse it in any encoder with a fast mode: make the code tables, their serialized headers and the variable-length escape sequences constants produced by a generator (the file marks a GENERATED CODE region). This pattern is like DEFLATE's fixed blocks, but with Brotli it also works on the dynamic-header path.

Pitfalls. Hand-editing generated tables. Forgetting that the stored Bits are already reversed and reversing them again. Letting header constants drift from the depth tables, which a round-trip test catches immediately. Exceeding the bit writer's per-call width: the fused entries stay at or below 30 bits so that one 64-bit write is always enough.
```


## Brotli: storing prefix codes compactly

### Simple prefix code: list up to four symbols, imply lengths

`c/enc/brotli_bit_stream.c: StoreSimpleHuffmanTree; c/dec/huffman.c: BrotliBuildSimpleHuffmanTable`. Sending code lengths for a full alphabet wastes bits when only 2-4 symbols occur. Send the symbol values instead, sorted by depth, and let a tree-select bit choose the shape. Trap: the decoder sorts symbols with equal lengths by value, so the encoder's codewords must be canonical.

```text
Problem: a prefix code over a 704-symbol alphabet that uses only three symbols would still need its whole code-length vector. When there are at most four live symbols, the possible complete code shapes are few enough to enumerate: 2 symbols get lengths {1,1}, 3 get {1,2,2}, and 4 get either {2,2,2,2} or {1,2,3,3}. So the code is described by its symbol values plus at most one shape bit.

Encoder (StoreSimpleHuffmanTree): write the 2-bit header value 1, which means simple code, then NSYM-1 in 2 bits. Sort the symbols by ascending depth with a small exchange sort, then write each symbol in max_bits bits. max_bits is the bit width of alphabet_size-1, computed by shifting until zero. With four symbols, one more bit says whether the first (shortest) symbol has depth 1, which selects the {1,2,3,3} shape. The depths come from a normal Huffman build (BrotliCreateHuffmanTree). A complete code over 2-4 leaves always has one of the listed shapes, so no other case can occur.

Decoder (ReadSimpleHuffmanSymbols, then BrotliBuildSimpleHuffmanTable): read the symbols. Reject any value >= alphabet_size_limit and reject duplicates with an O(n^2) pairwise check. If NSYM is 4, read the select bit and add it to the count, so case 3 means four symbols with flat lengths and case 4 means the skewed shape. Fill a small table directly. The position of a symbol in the list sets its length, and symbols that share a length are ordered by value. In case 2 the two length-2 symbols are swapped if needed. In case 3 all four are sorted. In case 4, val[2] and val[3] are swapped if needed. Table slots are indexed by the LSB-first bit pattern; for {1,2,3,3} the slots are 0,2,4,6 -> val0; 1,5 -> val1; 3 -> val2; 7 -> val3. The table is then doubled with memcpy until it reaches the root size.

The value ordering is what makes the format work. The encoder's actual codewords come from BrotliConvertBitDepthsToSymbols, which is canonical: within one length, lower symbol values get lower codes. That matches the decoder's value sort, so only the order by length has to be transmitted, and the encoder's sort by depth gives exactly that.

Cost: 4 header bits, NSYM*max_bits, and possibly 1 bit, so at most 49 bits. Reuse this for any per-block entropy code where tiny supports are common, such as distance or block-type codes in short blocks. Mistakes to avoid: sorting by value on the encoder side instead of by depth; forgetting the duplicate and range checks, which leave a malformed table; writing symbols with a width based on the histogram length instead of the nominal alphabet size. The decoder uses alphabet_size_max for the width but alphabet_size_limit for validity, because some alphabets are partly unusable.
```

### One-symbol code costs zero bits per symbol

`c/enc/brotli_bit_stream.c: BuildAndStoreHuffmanTree; c/dec/huffman.c: BrotliBuildSimpleHuffmanTable (case 0)`. A histogram with a single live symbol has no valid Huffman tree with depth at least 1. Store it as a one-entry simple code whose length is 0, so emitting the symbol writes nothing. Trap: the decoder table must still be filled to full root size with zero-length entries.

```text
Problem: Huffman construction gives a one-leaf tree depth 0, and many implementations either crash or pad it to a 1-bit code, wasting one bit per occurrence. Brotli streams often contain one-symbol codes, for example a distance code in a block that always uses the last distance, or a single block type. Making them free is worthwhile.

Encoder (BuildAndStoreHuffmanTree, also BrotliBuildAndStoreHuffmanTreeFast): scan the histogram and count non-zero entries, remembering up to four symbol indices in s4. Stop early once the count passes 4. If count <= 1, write a single 4-bit value of 1. Bits are LSB-first, so this is HSKIP/type = 1 (simple code) followed by NSYM-1 = 0. Then write the symbol in max_bits bits, set depth[s] = 0 and bits[s] = 0, and return. Later symbol emission does BrotliWriteBits(depth[s], bits[s]), which writes zero bits for that symbol. An empty histogram (count 0) is handled the same way with s4[0] = 0, so even an unused alphabet gets a well-formed code.

Decoder: ReadHuffmanCode sees the simple type with h->symbol == 0 and reads one symbol. BrotliBuildSimpleHuffmanTable case 0 sets table[0] = ConstructHuffmanCode(0, val[0]), then doubles the table with memcpy to 1 << root_bits entries. Every lookup returns that symbol with a bit count of 0, so the normal table-driven reading path consumes no input and needs no special branch. The code-length-code builder has the same idea: when only one code-length symbol is used (offset[0] == 0 after sorting), BrotliBuildCodeLengthsHuffmanTable fills all 32 entries with a length-0 code.

Cost: 4 + max_bits header bits once and nothing per symbol. Reuse this in any canonical-Huffman format where a degenerate alphabet is possible. Model it as a code of length 0 rather than as a special case in the hot decode loop.

Mistakes: assigning depth 1 "to be safe", which costs one bit per symbol and also breaks the Kraft completeness check of complex codes; leaving the table partly filled so a lookup on arbitrary peeked bits reads garbage; and on the encoder side, forgetting to clear depth/bits for the symbol when the arrays are reused from an earlier block.
```

### Run-length code 16: repeat previous non-zero length, chained in base 4

`c/enc/entropy_encode.c: BrotliWriteHuffmanTreeRepetitions; c/dec/decode.c: ProcessRepeatedCodeLength`. Long runs of equal code lengths need a compact form, but one repeat code with few extra bits covers only 3-6 copies. Consecutive repeat codes compose as digits of a mixed-radix number. Trap: the encoder must emit the digits most significant first and offset each by one.

```text
Problem: code-length vectors have long plateaus, for example 100 literals all of length 8. Code 16 means "repeat the previous non-zero length 3 + 2 extra bits times" (3..6). Instead of a separate long-repeat code, the format interprets back-to-back 16 codes as one longer run.

Decoder rule (ProcessRepeatedCodeLength): keep `repeat`, the total length of the current run, and `repeat_code_len`, the value being repeated. If the new code repeats a different value than the current run (16 repeats prev_code_len, 17 repeats 0), reset repeat to 0. Then: if repeat > 0, repeat = (repeat - 2) << extra_bits. After that, repeat += delta + 3. The number of symbols to emit now is the new repeat minus the old repeat. With 2 extra bits, one code covers 3..6 and two codes cover 7..22, and so on. A literal length (ProcessSingleCodeLength) resets repeat to 0, which ends any chain. Before writing anything, the decoder checks symbol + delta > alphabet_size. If it is exceeded, it forces space to 0xFFFFF, so the later completeness check fails.

Encoder (BrotliWriteHuffmanTreeRepetitions): if the value differs from previous_value, emit it literally once and decrement the count. Previous_value starts at 8 (BROTLI_INITIAL_REPEATED_CODE_LENGTH) on both sides. Fewer than 3 remaining copies are emitted literally. Otherwise: reps -= 3; loop { emit 16 with extra = reps & 3; reps >>= 2; if reps == 0 break; reps -= 1; }. Then reverse the emitted span (both symbols and extra bits), because the loop produced least significant digits first. The "-1 per further digit" is the inverse of the decoder's "-2 then +3". There is one special case: exactly 7 remaining copies get a literal first, leaving 6 = 3 + 3 for one code. Two 16 codes plus 4 extra bits would also encode 7, but the literal plus one code is the encoder's preferred choice.

Invariants: the 16 codes of one chain must be adjacent; something in between, such as a literal, restarts the count. The previous length is tracked separately from zeros (see the zero-run entry).

Cost: about log4(n) codes for a run of n. Reuse the chaining scheme whenever you want unbounded run lengths from a small, fixed alphabet of repeat symbols. Mistakes: writing digits LSB-first, forgetting to reverse the extra bits along with the symbols, and getting the "-2" in the decoder recurrence off by one. A round-trip test over every run length from 1 to 300 is the cheap way to catch all three.
```

### Zero runs via code 17 with independent previous-length state

`c/enc/entropy_encode.c: BrotliWriteHuffmanTreeRepetitionsZeros, BrotliWriteHuffmanTree`. Unused symbols create zero runs that interrupt plateaus of non-zero lengths. A separate code 17 with 3 extra bits, chained in base 8, encodes zeros without updating the remembered non-zero length. Trap: the literal 0 and code 17 must leave prev_code_len unchanged, or repeat-16 breaks.

```text
Problem: in sparse alphabets the code-length vector alternates between gaps of unused symbols and groups of used ones. If zeros counted as the "previous length", every group after a gap would need its length literal re-sent, and code 16 could not repeat a zero run.

Solution: two repeat codes with separate meaning. Code 17 means "3 + 3 extra bits zeros" (3..10), and consecutive 17s chain in base 8 by the same recurrence as code 16 ((repeat - 2) << 3, plus delta + 3). Code 16 always repeats the last non-zero length. On both sides, zeros do not change that state. In ProcessSingleCodeLength, prev_code_len is assigned only when code_len != 0. In BrotliWriteHuffmanTree, previous_value = value is updated only in the non-zero branch. So a run of 5s, a zero gap, then more 5s can resume with a 16 directly, with no literal 5 needed.

Encoder (BrotliWriteHuffmanTreeRepetitionsZeros): no "different from previous" literal is needed, because 17 states its value itself. If exactly 11 zeros remain, emit one literal 0 first. 11 - 3 = 8 would otherwise need two 17 codes, while 10 fits one code with extra bits 7. Fewer than 3 zeros are emitted as literals. Otherwise reps -= 3, emit digits reps & 7, shift by 3, subtract 1 for each further digit, and reverse the span. In the decoder, a 17 following a 16 run (or the reverse) changes repeat_code_len, which resets the chain, so the two kinds of run never merge.

When zero runs are not encoded (use_rle_for_zero false), each zero becomes a literal 0, which is still correct.

Cost: base-8 digits, so long gaps (hundreds of unused distance symbols) cost only a few codes. Reuse this whenever a vector mixes "absent" with repeated values. Give absence its own run code and keep it out of the "last value" state. DEFLATE has the same two ideas (codes 16/17/18), but DEFLATE has two zero codes of different lengths and no chaining.

Mistakes: updating the previous value on zeros; letting a 17 after a 16 extend the 16 count, which Brotli prevents by comparing repeat_code_len; initializing the previous length differently on the two sides (both use 8); and forgetting that a decoder must bound-check symbol + delta against the alphabet size before writing.
```

### Code-length-code lengths in a fixed probability order with skip and trim

`c/enc/brotli_bit_stream.c: BrotliStoreHuffmanTreeOfHuffmanTreeToBitMask (kStorageOrder); c/dec/decode.c: kCodeLengthCodeOrder`. The 18 lengths of the code-length alphabet are sent in a fixed order where likely-used symbols come first. Trailing zeros are dropped and a 2-bit HSKIP removes leading zeros. Trap: trimming is allowed only when at least two codes are used; the decoder stops on Kraft completion, not on a count.

```text
Problem: the complex prefix code is sent as symbol lengths (0..15 plus repeat codes 16/17), which are themselves Huffman-coded with an 18-symbol code-length code. Its 18 lengths must be sent too, and they are often mostly zero, typically at the long-length end.

Order: both sides use the same table {1,2,3,4,0,5,17,6,16,7,8,9,10,11,12,13,14,15}. Short code lengths and the zero codes come first, rare long lengths last. So the used entries cluster at the front and the tail is usually all zero.

Encoder steps: (1) If more than one code-length symbol is used (num_codes > 1), set codes_to_store by walking back from 18 while code_length_bitdepth[kStorageOrder[i-1]] == 0. (2) Compute skip_some: 2 if the first two ordered entries are zero, 3 if the first three are. Write it in 2 bits. That 2-bit field shares the header with the type: value 1 is taken by "simple code", so the possible skips are 0, 2 and 3. (3) Write the entries from skip_some to codes_to_store with the static 2-4 bit code.

Decoder (ReadCodeLengthCodeLengths): start at index HSKIP (sub_loop_counter) and write each decoded value into code_length_code_lengths[kCodeLengthCodeOrder[i]]. The read loop does not know codes_to_store. Instead it keeps space = 32 and subtracts 32 >> v for each non-zero v, and breaks once space reaches 0 (or wraps). Every entry not read stays zero from the earlier memset. That is why the encoder may trim only after the last non-zero entry: the decoder stops exactly when the code becomes complete, which happens at the last non-zero entry.

Trap: with only one used code-length symbol, space never reaches 0, so the decoder reads all 18 entries. The encoder therefore keeps codes_to_store = 18 when num_codes <= 1 and writes the trailing zeros (2 bits each). Afterwards the decoder accepts num_codes == 1 or space == 0.

Cost: 2 bits of HSKIP plus 2-4 bits per stored entry, about 30-72 bits. Reuse this as "order a small alphabet by expected use and let completeness end the list". It removes an explicit count field (DEFLATE's HCLEN) at no cost. Mistakes: the two order tables drifting apart, trimming in the single-code case, and emitting skip value 1.
```

### Static variable-length code for 0..5 decoded by a 4-bit peek

`c/enc/brotli_bit_stream.c: kHuffmanBitLengthHuffmanCodeSymbols/BitLengths; c/dec/decode.c: kCodeLengthPrefixLength, kCodeLengthPrefixValue`. The code-length-code lengths (0..5) need a cheap, fixed entropy code. A 6-symbol static prefix code of 2-4 bits is used, written as pre-reversed bit patterns and decoded by a 16-entry lookup on 4 peeked bits. Trap: near end of input, fewer than 4 bits may exist.

```text
Problem: each of up to 18 code-length-code lengths has a value 0..5. Five fixed bits per entry would be wasteful, because 0, 3 and 4 dominate in practice. Defining a second adaptive code would be circular.

Code: 0 -> 00, 3 -> 01, 4 -> 10, 2 -> 110, 1 -> 1110, 5 -> 1111 (as documented in the encoder comment). The bit writer is LSB-first, so the encoder stores the patterns already bit-reversed as integers: kHuffmanBitLengthHuffmanCodeSymbols = {0,7,3,2,1,15} with lengths {2,4,3,2,2,4}, indexed by value. Writing one entry is a single BrotliWriteBits(len[l], sym[l]).

Decoder: peek 4 bits as ix, look up kCodeLengthPrefixLength[ix] (how many bits to drop) and kCodeLengthPrefixValue[ix] (the value). The 16-entry tables replicate each code over all 4-bit suffixes. For example, every ix with low bits 00 gives length 2, value 0. Because the longest code is 4 bits, one lookup always resolves an entry, with no tree walk.

Streaming detail: if BrotliSafeGetBits(br, 4) fails, the decoder takes the available bits (or 0 if none) as ix and checks kCodeLengthPrefixLength[ix] <= available_bits. Higher bits that are missing read as 0, so a short code can still be resolved correctly. Only if the code really needs more bits does it save sub_loop_counter, num_codes and space and return NEEDS_MORE_INPUT.

The encoder's fast path also uses a whole static code-length code: StoreStaticCodeLengthCode writes one constant 40-bit word, and runs are emitted from precomputed tables (kZeroRepsDepth/Bits, kNonZeroRepsDepth/Bits indexed by run length). This avoids building the code-length code at all.

Cost: 2-4 bits per entry; decoding is two table loads and one bit drop. Reuse this pattern, "pre-reversed codes for an LSB-first writer plus a full-width peek table for the reader", for any small fixed prefix code. Mistakes: storing codes MSB-first for an LSB-first writer (the decoded values silently come out wrong); building the peek table without replicating each code over all suffixes; and when bits are short, dropping bits before confirming that the code length fits.
```

### Deciding per class whether run-length coding pays

`c/enc/entropy_encode.c: DecideOverRleUse, BrotliWriteHuffmanTree`. Repeat codes cost a symbol plus extra bits and also flatten the code-length-code histogram, so they can lose on short or irregular vectors. Count long runs separately for zeros and non-zeros and enable each only when runs average more than two symbols. Trap: run counters start at 1.

```text
Problem: using repeat codes 16/17 on every run of 3 or more is not always a win. Each repeat code takes up probability in the code-length code, and short runs such as 3 or 4 copies save little compared with 3 literal symbols that may each cost only 2 bits. The choice is binary per vector and per kind of run.

Algorithm (DecideOverRleUse), run on depth[0..new_length) after trailing zeros are trimmed: walk maximal runs. A zero run of length >= 3 adds its length to total_reps_zero and increments count_reps_zero. A non-zero run of length >= 4 does the same for the non-zero counters (4, because a non-zero run's first copy is usually a literal). Both counters start at 1, not 0. Then use_rle_for_zero = total_reps_zero > 2 * count_reps_zero, and similarly for non-zero. Starting at 1 acts as a prior: a single run of 3 zeros gives 3 > 4, which is false, so isolated short runs do not turn RLE on. The test asks whether qualifying runs are, on average, clearly long enough to beat the per-code overhead.

Gate: BrotliWriteHuffmanTree runs the decision only when the alphabet length is > 50 ("shorter codes seem not to benefit from RLE"). For small alphabets both flags stay false and every length is a literal. When a flag is off, the run-scanning loop takes reps = 1 for that class. Each symbol then goes through the repetition writers with one repetition, which produce a literal. The bitstream is still valid, because the decoder never depends on whether RLE was used.

Cost: one linear pass. It is a heuristic, not an exact cost comparison: it does not build both encodings and measure them. That is what keeps it cheap enough to run for every histogram.

Reuse: any two-level entropy format, such as DEFLATE-style tree headers or palette run codes, where optional run symbols compete with literals inside the same small code. Separate the decision by kind of run, since zero gaps and plateaus behave differently. Mistakes: starting counters at 0 (one lucky run turns RLE on); measuring runs on the untrimmed vector, so the trailing zero run that is never sent inflates the zero statistics; and forgetting that the decoder needs no flag for any of this.
```

### Smoothing histograms so Huffman depths form runs

`c/enc/entropy_encode.c: BrotliOptimizeHuffmanCountsForRle`. Noisy symbol counts give jagged code lengths that run-length coding cannot compress. Before building the code, replace near-equal stretches of counts with their average and fill isolated zeros. This trades a little coding efficiency for a much cheaper code description. Trap: don't fill zero runs or small histograms.

```text
Problem: the cost of a block is the code description plus the coded data. With large alphabets and moderate data (command or distance codes), sampling noise turns lengths like 7,8,7,7,8 into vectors with no runs, which makes the header expensive. Equalizing nearly equal counts makes their depths equal, and the run codes then collapse them.

Steps: (1) Return unchanged if fewer than 16 non-zero counts. (2) Trim trailing zeros; return if all zero. (3) If fewer than 5 non-zeros, return. If the smallest non-zero count is < 4 and there are fewer than 6 zeros, set every isolated zero (non-zero on both sides) to 1. This removes holes that would split runs, at the cost of codes for symbols that never occur. (4) Return if fewer than 28 non-zeros. (5) Mark good_for_rle positions: existing runs of equal counts with zeros >= 5 or non-zeros >= 7 long. These are protected and left alone. (6) Scan with a stride in 24.8 fixed point. limit starts as 256 * mean(counts[i..i+2]) + 420. Once the stride reaches 4 it becomes the rounded running mean, with +120 added at exactly stride 4. A stride ends at the end, at a protected position or its right neighbor, or when 256*counts[i] differs from limit by streak_limit (1240, about 4.8 counts) or more. That last test is written as one unsigned comparison: (256*c - limit + streak_limit) >= 2*streak_limit, a two-sided range check that uses wraparound. (7) When a stride of >= 4 (or >= 3 with sum 0) ends, overwrite its counts with round(sum/stride), at least 1 unless the sum is zero, so all-zero strides stay zero and absent symbols do not gain codes.

It is called from metablock.c on literal, command and distance histograms before the prefix codes are built. The counts change, so the resulting depths are slightly suboptimal for the data. The design bet is that the saved header bits outweigh this.

Cost: linear time, in place, with a byte scratch array of the histogram length. Reuse it whenever a format sends its code lengths and blocks are small relative to the alphabet. Mistakes: averaging a stride into a protected run; letting a rounded average of 0 erase used symbols (that would make the code unable to encode the data); and writing the range test with signed arithmetic and only one side.
```

### Kraft space sum: completeness check and implicit end of list

`c/dec/decode.c: ReadSymbolCodeLengths, ProcessSingleCodeLength, ReadHuffmanCode`. The decoder must reject over- or under-subscribed codes and learn where the length list ends without a count field. It starts with space 2^15, subtracts 2^(15-len) per length, and stops when space reaches 0. Trap: unsigned wraparound must still lead to an error.

```text
Problem: a code-length vector from an untrusted stream may describe a code that is over-full (ambiguous) or has holes (some bit patterns decode to nothing). Table builders tend to read out of bounds on either. The stream also has to say how many lengths follow.

Mechanism: before the symbol lengths, ReadHuffmanCode sets h->space = 32768 (2^15, the maximum code length is 15). Each non-zero length L subtracts 32768 >> L (ProcessSingleCodeLength). A repeat of length L over n symbols subtracts n << (15 - L) (ProcessRepeatedCodeLength). The loop runs while symbol < alphabet_size && space > 0. When the sum of 2^-L reaches exactly 1, the code is complete and reading stops. All later symbols keep length 0, so the encoder never sends the trailing zeros (BrotliWriteHuffmanTree trims them). After the loop the decoder requires space == 0, otherwise it fails with ERROR_FORMAT_HUFFMAN_SPACE. space is unsigned, so over-subscription wraps it to a huge value. The loop then continues until the alphabet ends and the final check fails. A repeat that runs past the alphabet sets space = 0xFFFFF on purpose to reach the same error.

The code-length code uses the same idea at a smaller scale: space = 32, subtract 32 >> v, break when space - 1U >= 32U, which in one unsigned comparison catches both "exactly 0" and "wrapped". It accepts num_codes == 1 as the single allowed incomplete case, because that code is decoded with zero bits.

What this guarantees: only complete prefix codes reach BrotliBuildHuffmanTable, so every root and second-level table slot gets filled. Trailing zeros cost nothing and there is no length field.

Cost: one subtraction per symbol. Reuse it in any decoder that accepts code lengths: the check is cheaper and stricter than validating while building the table, and the early stop is free compression. Mistakes: using signed space and testing only < 0, which misses under-subscription; checking only at the end, which leaves a window where too many lengths are read; on the encoder side, trimming zeros but sending a code that is not complete, such as a length-limited Huffman build that leaves slack (the decoder would read past the real data); and forgetting the single-symbol exception.
```

### Single used code-length symbol is sent in zero bits

`c/enc/brotli_bit_stream.c: BrotliStoreHuffmanTree (num_codes == 1 branch)`. When the code-length sequence uses only one symbol, for example all lengths equal to 8, its Huffman code is degenerate. The encoder sets that symbol's depth to 0 after writing the header, so the sequence costs only extra bits. Trap: the header must still advertise a nonzero depth.

```text
Problem: the code lengths of a complex code are themselves Huffman-coded. If the run-length sequence consists of one symbol only, for example all 256 literal lengths equal 8 and RLE is off, a normal Huffman build gives that symbol depth 1. Each element of the sequence would then cost one useless bit.

Technique (BrotliStoreHuffmanTree): (1) Convert depths into the RLE symbol sequence (BrotliWriteHuffmanTree) and build its 18-bin histogram. (2) Count distinct used symbols, stopping at 2, and remember the symbol `code` if there is only one. (3) Build the code-length code with a depth limit of 5 and its canonical bits. (4) Write its lengths with BrotliStoreHuffmanTreeOfHuffmanTreeToBitMask. In the single-symbol case the stored length is non-zero (whatever the builder produced) and all 18 entries are written untrimmed. (5) Then, only for the symbol stream, set code_length_bitdepth[code] = 0. BrotliStoreHuffmanTreeToBitMask then writes 0 bits for each symbol and still appends the 2 or 3 extra bits for 16/17.

Why the decoder agrees: ReadCodeLengthCodeLengths accepts the vector because num_codes == 1, even though space != 0. BrotliBuildCodeLengthsHuffmanTable sorts the symbols and sees that every slot but one holds a zero-length symbol (offset[0] == 0). It fills all 32 table entries with ConstructHuffmanCode(0, sorted[0]), so each lookup consumes 0 bits and yields that symbol. The transmitted non-zero length only marks which symbol is used. Its value is ignored for the bit cost.

Cost: nothing extra. It removes one bit per code length for flat codes, which adds up across the many histograms of a large metablock.

Reuse: any two-level scheme where the inner code can be degenerate. Keep "which symbol" in the header and the actual bit cost in the payload separate, and make both sides agree that a lone symbol costs 0 bits. Mistakes: zeroing the depth before writing the header, which advertises an empty code; trimming trailing zeros in this case, which desynchronizes the decoder because it reads until 18 entries; and forgetting that extra bits for repeat codes are still written.
```


## Brotli: decoder tables for prefix codes

### Two-level prefix table with relative subtable links

`c/dec/huffman.c: BrotliBuildHuffmanTable; c/dec/decode.c: DecodeSymbol`. Decoding codes up to 15 bits needs one lookup for common symbols without a 32K table. An 8-bit root table holds either the symbol or a link whose bits field is over 8. Trap: the link's offset is relative to the root slot that holds it, not to the root start.

```text
Problem: Brotli prefix codes can be up to 15 bits long. A flat table would need 32768 entries per tree, and there can be hundreds of trees. Most symbols in real data have short codes, so the decoder wants one memory access for them and two for the rest.

The representation is HuffmanCode {uint8 bits; uint16 value}. In the root table (HUFFMAN_TABLE_BITS = 8) an entry with bits <= 8 is a leaf: value is the symbol and bits is its code length. An entry with bits > 8 is a link. Its bits field holds root_bits + subtable_bits, the longest code length below that root prefix. Its value holds the distance from this root slot to the subtable. The builder writes it as root_table[sub_key] = Construct(table_bits + root_bits, (table - root_table) - sub_key). Entries in a subtable store len - root_bits, the number of bits still to consume.

Decoding (DecodeSymbol) needs at least 15 valid bits in the window. ReadSymbol obtains them through BrotliGet16BitsUnmasked:
  table += bits & 0xFF;
  if (table->bits > 8) { nbits = table->bits - 8; drop(8); table += table->value + ((bits >> 8) & mask(nbits)); }
  drop(table->bits); return table->value;
The pointer has already moved to the root slot, so adding a value relative to that slot lands on the subtable start. The decoder never needs to keep the root base address. This saves a register and an add in the hottest loop. The leaf path and the link path end in the same drop and return. The bits field means "more to come" or "this many bits" only by comparison with 8.

Cost: the root has 256 entries. Subtables are packed right after it, and the builder returns the total size. A tree uses at most alphabet+376 entries. Each entry is 4 bytes after padding. On 32-bit ARM, BROTLI_HUFFMAN_CODE_FAST_LOAD switches the type to an aligned uint32 with bits in the low byte and value in the high half. The macros BROTLI_HC_MARK_TABLE_FOR_FAST_LOAD, BROTLI_HC_ADJUST_TABLE_INDEX and BROTLI_HC_FAST_LOAD_BITS/VALUE then load the entry once and extract both fields with shifts. Code that reads entries in hot paths must go through those macros so that both layouts work.

Reuse it for any table-driven variable-length decoding: Huffman, prefix-coded opcodes, or tokenizers with a skewed length distribution. Pick the root width so that it covers most of the probability mass. With a maximum length L, two levels are enough when L - root <= the subtable index width; here both are at most 8 (checked with DCHECK).

Pitfalls: storing an absolute subtable offset and then adding it to the already-advanced pointer. Forgetting that the second-level index must be masked to the subtable's own width (entry.bits - 8), not to 7 bits. Dropping the root bits only after the second lookup, which shifts the index. Assuming 16-bit value fields are always enough: tables built from untrusted lengths stay small only because the lengths were validated first (see the Kraft-sum entry).
```

### Canonical code counter in bit-reversed space

`c/dec/huffman.c: BrotliReverseBits, BROTLI_REVERSE_BITS_LOWEST, BrotliBuildHuffmanTable`. Brotli reads bits LSB-first, but canonical codes are assigned MSB-first. The builder keeps the code left-aligned in an 8-bit field, adds a step that halves at each length, and reverses with a 256-byte table or ARM rbit. Trap: a code is left-aligned, not right-aligned, so lengthening it is not a shift.

```text
Problem: canonical prefix codes are defined by counting: the next code of the same length is code+1, and moving to a longer length shifts left. The bit reader, however, gives the first code bit in the least significant position. A table index therefore has to be the bit-reversal of the canonical code. Computing reverse(code, len) for every symbol with a different len is slow and easy to get wrong.

The trick is to keep the code left-aligned in a fixed 8-bit field (bits 7..0, MSB first). Let key_step be BROTLI_REVERSE_BITS_LOWEST, which is 1<<7 for length 1. Adding key_step is code+1 at the current length. When the length grows by one, the code would shift left by one. In left-aligned form the code value stays where it is and the step halves (key_step >>= 1). The builder never shifts the key. Every index is then BrotliReverseBits(key), a reversal over the full 8-bit field, the same for all lengths. The reversed value has the code's first bit at bit 0, which is what a peek from the LSB-first reader returns.

The second level uses the same counter idea with its own sub_key and sub_key_step. It starts with sub_key = LOWEST << 1, which means "no subtable open yet" and forces allocation of the first subtable. Whenever sub_key overflows to that value again, the current subtable is full and a new one starts. The root key continues counting with key_step = LOWEST >> (root_bits - 1), the step for a root_bits-long code. Each new subtable then takes the next free root prefix. The link is written at root_table[BrotliReverseBits(key)].

Platform detail: without hardware support, kReverseBits is a 256-byte table and BROTLI_REVERSE_BITS_BASE is 0. With BROTLI_RBIT (ARMv7/v8 rbit), BASE is regwidth - 8, so the key lives in the top 8 bits of the register. A full-register reversal then directly yields the 8-bit reversed index. The same builder code works for both because LOWEST is defined relative to BASE.

Cost: one table lookup or one instruction per symbol, and no per-length reversal routine. It requires every code length handled within one table to be at most 8. That is why root_bits <= 8 and 15 - root_bits <= 8 are checked with DCHECK.

Reuse it whenever you build decode tables for an LSB-first bitstream (Deflate, Brotli, many image formats) from canonical lengths. For MSB-first streams you need no reversal and simply right-align.

Pitfalls: adding 1 to a right-aligned code and reversing with a per-length width works, but is slower and duplicates logic. Keeping a left-aligned key but shifting it when the length changes double-counts. Using a reversal width other than the field width used for the key. Forgetting that the overflow sentinel (LOWEST<<1) must be outside the 8-bit range.
```

### Strided replication and power-of-two doubling of tables

`c/dec/huffman.c: ReplicateValue, BrotliBuildHuffmanTable root fill, BrotliBuildSimpleHuffmanTable`. A code shorter than the table width must own every index whose low len bits match it. Write it at stride 2^len, and build an undersized table and memcpy-double it. Trap: replicating forward past end, or doubling before every short code is placed.

```text
Problem: a lookup table indexed by w peeked bits must return the same entry for every index whose low len bits equal the reversed code. The higher w - len bits belong to the next symbol and are arbitrary. There are 2^(w-len) such indexes.

ReplicateValue(table, step, end, code) writes the entry at table[end-step], table[end-2*step], ..., table[0]. It runs a do/while counting end down to 0, with table already pointing at the reversed code's index. Here step = 2^len and end is the table size. Because the reversed code is less than step, all writes stay in range. Because step divides end, the loop hits 0 exactly. The builder doubles step at each length (step <<= 1), alongside the key-step halving. The same routine serves the root table (end = root size) and every subtable (end = subtable size).

When the longest code is shorter than root_bits, the root fill shrinks the work. It sets table_bits = max_length and builds a 2^max_length table first. Then it repeats memcpy(&table[size], &table[0], size*sizeof) with size <<= 1 until the size equals 1 << root_bits. This is valid because an index's meaning depends only on its low max_length bits. Copying the whole lower half into the upper half is exactly replication with a stride equal to the current size. BrotliBuildSimpleHuffmanTable does the same: it writes 1, 2, 4 or 8 entries by hand and doubles to 256. It returns the goal size, so callers always see a full root.

Cost: total writes equal the table size, which is the minimum for a dense table. Doubling with memcpy replaces many small strided stores with a few large block copies. This matters because many trees in a Brotli stream are small, such as block-type and context-map codes.

Reuse it in any dense table indexed by a fixed-width peek: Huffman tables, decode tables for variable-length opcodes, and glyph or state tables where low bits decide the entry. Doubling works only if all short codes are placed before copying, and only if no longer code will later overwrite a slot that was copied.

Pitfalls: starting the loop at 0 and stepping forward with a different termination test, which is off-by-one prone. Using a step of 2^(w-len) instead of 2^len; the right one depends on whether the index is reversed. Doubling the root and then filling links into the copies. Brotli does links after doubling, and each link is written once at its own reversed slot. Returning the shrunk size to the caller instead of the full root size, which breaks the packing offsets of the next tree.
```

### Sizing each subtable from remaining length counts

`c/dec/huffman.c: NextTableBitSize`. Each second-level table should be just wide enough for the codes that share its root prefix. Walk the histogram of remaining lengths, subtracting counts from the free slots and doubling them per extra bit. Trap: the counts must be decremented as symbols are placed and the code must be complete.

```text
Problem: a fixed subtable width of 15 - root_bits = 7 bits would waste memory and cache when only a couple of long codes hang off a root prefix. Each subtable should be the smallest power of two that holds every code starting with its root prefix.

NextTableBitSize(count, len, root_bits) is called when a new subtable is opened for a code of length len. It begins with left = 1 << (len - root_bits) free slots at the current depth. In a loop it subtracts count[len], the number of not-yet-placed codes of this length. If left <= 0 the subtable is full at this depth and it stops. Otherwise it goes one bit deeper: len++ and left <<= 1, because each free slot splits into two. The loop is capped at BROTLI_HUFFMAN_MAX_CODE_LENGTH. The result is len - root_bits.

Two invariants make this correct. First, codes are assigned in canonical order: shortest first, then by symbol. The codes that follow the current one fill this root prefix's subtree completely before any code moves to the next prefix. Counting how many of the remaining codes fit gives the subtree depth. Second, BrotliBuildHuffmanTable decrements count[len] as it places each symbol in the loop for (; count[len] != 0; --count[len]). So the histogram always describes only the codes not yet placed. The caller's histogram is mutated; it is scratch state.

The root entry for the subtable stores table_bits + root_bits. The decoder therefore knows the subtable width from the link itself and masks exactly that many bits.

Cost: O(15) per subtable, negligible. The saving is in table size. The worst case per tree is bounded (alphabet + 376 entries, see the next entry), and typical trees are much smaller.

Reuse it for any multi-level table builder (zlib's inflate_table uses the same idea) where you want variable-width secondary tables. It also works with more than two levels if you recompute at each level.

Pitfalls: using the original histogram instead of the remaining counts, which over-sizes later subtables. Running it on an incomplete or over-subscribed code. Then left may never reach 0 before the cap, or symbols of the next prefix get placed into this subtable. Brotli rejects such codes before building (space must be exactly 0). Forgetting the cap and walking past the histogram for malformed input. Choosing the width from the current symbol's length alone; a subtable holding a 9-bit and a 15-bit code needs 7 bits.
```

### Worst-case table sizes fixed at compile time

`c/dec/huffman.h: BROTLI_HUFFMAN_MAX_SIZE_26/258/272; c/dec/state.c: BrotliDecoderHuffmanTreeGroupInit`. Building tables from untrusted lengths must never overflow, yet allocating per tree is slow. Precompute each alphabet's maximum two-level size, allocate once, and pack trees using the sizes the builder returns. Trap: a bound for the largest alphabet is not enough when simple codes can name symbols beyond the limit.

```text
Problem: a decoder builds many prefix tables while parsing headers: up to 256 literal trees, 256 command trees, distance trees, and block-type, block-length and context-map trees. The table size depends on the code shape, which comes from the attacker-controlled stream. The decoder needs a hard upper bound, ideally a constant, so that it can allocate once and skip bounds checks during building.

The code relies on precomputed maxima for a root of 8 bits and lengths up to 15. BROTLI_HUFFMAN_MAX_SIZE_26 = 396 covers block-length codes. 632 covers 258 symbols (block types) and 646 covers 272 symbols (context map). These sizes back fixed arrays: s->block_type_trees holds 3*632 + 3*396 entries, indexed as tree_type * BROTLI_HUFFMAN_MAX_SIZE_258, and the header arena holds context_map_table[646]. The code-length code (5-bit maximum) uses a fixed table[32]. For tree groups, BrotliDecoderHuffmanTreeGroupInit uses alphabet_size_limit + 376 per tree. The comment explains 376 as the 256-entry root plus 4+7+15+31+63 for the subtable mix, found with an "enough" calculator and slightly generous for tiny alphabets. One allocation holds the HuffmanCode* array of ntrees pointers followed by all the codes. Pointer alignment is assumed to be at least that of HuffmanCode.

Inside that block the trees are packed tightly, not at fixed strides. HuffmanTreeGroupDecode sets htrees[i] = h->next and then h->next += table_size, where table_size is the value returned by BrotliBuildHuffmanTable or BrotliBuildSimpleHuffmanTable. The worst-case reservation is ntrees * max, but typical use is much smaller and stays cache-friendly.

The group struct keeps both alphabet_size_max and alphabet_size_limit. For large-window distance codes the format's maximum alphabet can exceed the useful limit. Simple codes read symbols with log2(max) bits, while the table bound and validity checks use the limit (v >= alphabet_size_limit is rejected). The bound is valid only because symbols are checked against the limit.

Cost: some over-reservation per group. In return there is no reallocation, no per-tree malloc, and no overflow checks in the builder.

Reuse it when building data-dependent structures from untrusted input. Derive or compute the worst case offline, encode it as constants, assert the builder's preconditions, and pack the results by their actual size.

Pitfalls: deriving the bound for the complete-code case only. Without the Kraft check, malformed codes could exceed it. Sizing by the maximum alphabet while validating against a smaller one, or the reverse. Using fixed strides when packing, which throws away the memory win. Forgetting that the builder's return value must include the full root even when the root was built shrunk and then doubled.
```

### Per-length symbol chains with negative-index list heads

`c/dec/decode.c: ProcessSingleCodeLength, ReadHuffmanCode (HUFFMAN_COMPLEX); c/dec/huffman.c: BrotliBuildHuffmanTable`. Canonical table building needs symbols grouped by length in symbol order. Thread one singly linked list per length through a single array as lengths are decoded, with the heads stored at indexes -16..-1. Trap: without the 0xFFFF sentinel on the heads, the max-length scan misreads lists that are still empty.

```text
Problem: canonical code assignment visits symbols sorted by (length, symbol). The usual approach decodes all lengths into an array, builds a histogram, computes offsets, and counting-sorts. That takes two passes over up to 704 symbols for every tree.

Brotli sorts while the lengths are decoded. The arena has symbols_lists_array[16 + 704], and h->symbol_lists = &symbols_lists_array[16], so indexes -16..-1 are addressable. Index len - 16 is the list head for code length len (0..15). Before decoding lengths, ReadHuffmanCode sets next_symbol[i] = i - 16 (the tail starts at the head) and symbol_lists[i - 16] = 0xFFFF for every i.

When symbol s gets nonzero length L, ProcessSingleCodeLength runs symbol_lists[next_symbol[L]] = s; next_symbol[L] = s; and also code_length_histo[L]++. This appends s to list L. The link for s is stored in slot s, which is free because each symbol appears in exactly one list. Symbols arrive in increasing order, so every list is already sorted by symbol. ProcessRepeatedCodeLength appends a whole run the same way, keeping next in a local and writing the tail back once.

When building, BrotliBuildHuffmanTable walks list L by starting at symbol = L - 16 and repeating symbol = symbol_lists[symbol] count[L] times. The tails are never terminated, because the histogram says how many links to follow. Finding the longest used length is a scan from the top: start max_length at -1 (the head for length 15), run while (symbol_lists[max_length] == 0xFFFF) max_length--;, then add 16. An untouched head still holds 0xFFFF, which is not a valid symbol.

Cost: one store and one tail update per symbol, done in the same pass as entropy decoding of the lengths. There is no separate sort and no per-length buffers. Memory is one uint16 per symbol plus 16 heads.

Reuse it for any bucket-by-key-while-streaming problem where keys are small integers and items arrive in the desired secondary order. It is a stable bucket sort without a second pass. The pointer offset trick (base + K) lets you address sentinel or head slots with small negative indexes without separate arrays.

Pitfalls: forgetting to reinitialize the heads and tails per tree. Skipping the 0xFFFF sentinel and then scanning heads that hold stale links. Following links until a terminator that was never written instead of using the count. Running the max-length scan when every length is zero. It would walk below the array; Brotli rules this out by requiring the Kraft sum to be exact before building. Note that the code-length-code builder (BrotliBuildCodeLengthsHuffmanTable) uses a classic counting sort with offsets filled backwards instead, because its 18 symbols are known up front.
```

### Kraft-sum space accounting with poison value

`c/dec/decode.c: ReadSymbolCodeLengths, ProcessRepeatedCodeLength, ReadCodeLengthCodeLengths, ReadHuffmanCode`. A table builder fed over-subscribed or incomplete lengths overruns or leaves holes. Start a budget at 2^15, subtract 2^(15-len) per symbol and require exactly zero. A run past the alphabet sets space to 0xFFFFF so the same check fails. Trap: the unsigned budget can wrap.

```text
Problem: the builders in huffman.c assume a complete prefix code. NextTableBitSize, the subtable overflow sentinel and the fixed size bounds all rely on it. Lengths come from the stream, so the decoder must reject any length set whose Kraft sum is not exactly 1. The check is folded into decoding, so no extra pass is needed.

For symbol lengths, h->space starts at 32768 (2^15, the maximum length). Each nonzero length L subtracts 32768 >> L (ProcessSingleCodeLength). A run of repeat_delta symbols with length L subtracts repeat_delta << (15 - L) (ProcessRepeatedCodeLength). The decoding loop runs while (symbol < alphabet_size && space > 0), so a complete code ends the reading early. Any symbols that follow implicitly get length 0. Afterwards ReadHuffmanCode fails with BROTLI_DECODER_ERROR_FORMAT_HUFFMAN_SPACE if space != 0. Space is unsigned, so an over-subscribed code wraps to a huge value. The loop keeps going until the alphabet ends, and the final check catches it.

Repeat codes can describe a run that goes past the alphabet. ProcessRepeatedCodeLength then sets *symbol = alphabet_size and *space = 0xFFFFF. That ends the loop and makes the existing space check fail, with no separate error path inside the hot inline helper. The same helper serves both the fast and the safe length decoders.

The code-length code (18 symbols, lengths up to 5) uses space = 32 and subtracts 32 >> v. ReadCodeLengthCodeLengths stops early with if (space - 1U >= 32U) break;. One unsigned comparison catches both space == 0 (0 - 1 wraps to the maximum) and a wrapped negative space. The result must satisfy num_codes == 1 || space == 0. The one-code exception matches the builder's special case, which fills all 32 entries with a zero-bit code when only one symbol has a nonzero length.

Simple codes skip the sum check, since their shapes are fixed. Instead ReadSimpleHuffmanSymbols rejects symbols >= alphabet_size_limit and duplicate symbols, which would make two leaves decode the same value.

Cost: a shift and a subtract per symbol, done in registers in the fast path.

Reuse it in every decoder that accepts code lengths from input: Deflate, JPEG, PNG and custom formats. It is a cheap, exact completeness test and it lets the builder skip its own checks.

Pitfalls: checking only <= 0 (over-subscription) and accepting incomplete codes. The table then has holes, and garbage entries are decoded. Using a signed int and missing the wrap logic. Allowing the single-symbol exception in one place but not handling zero-bit entries in the decoder. Emitting a separate error inside the inline repeat helper rather than poisoning the state, which complicates the resumable fast and safe split.
```

### Fixed-shape tables for one-to-four-symbol codes

`c/dec/huffman.c: BrotliBuildSimpleHuffmanTable; c/dec/decode.c: ReadSimpleHuffmanSymbols, SafeDecodeSymbol`. Tiny codes are frequent, and sending full length vectors wastes bits. A 2-bit count and a shape bit select a fixed tree, and the symbols are sorted into canonical order and written at reversed indexes. Trap: a single symbol has a zero-bit code that must decode even with no input.

```text
Problem: many trees in a stream (block types, context maps, sparse distance alphabets) have 1 to 4 symbols. Sending code lengths for them costs dozens of bits, and building a table through the generic path is overkill.

The format: 2 bits read as NSYM-1, then the symbols, each in max_bits bits, where max_bits is the bit count of alphabet_size_max-1. Log2Floor here actually counts significant bits. For four symbols, one more bit chooses lengths [2,2,2,2] or [1,2,3,3], and the decoder folds it in as h->symbol += bits, giving cases 3 or 4. ReadSimpleHuffmanSymbols rejects symbols >= alphabet_size_limit and duplicates, using an O(n^2) scan that is fine for n <= 4.

BrotliBuildSimpleHuffmanTable writes the leaves directly in bit-reversed index order:
- 1 symbol: table[0] = {0 bits, s}. Decoding consumes nothing.
- 2 symbols: both 1-bit, smaller value at index 0.
- 3 symbols: val[0] gets 1 bit (indexes 0 and 2). The other two get 2 bits, the smaller at index 1 (reversed 10) and the larger at 3.
- 4 symbols of length 2: sort all four, then assign indexes 0, 2, 1, 3. These are the reversals of the canonical codes 00, 01, 10, 11.
- [1,2,3,3]: val[0] at 0, 2, 4, 6; val[1] at 1 and 5; the two 3-bit leaves at 3 and 7, ordered by value.
The sorting reproduces canonical order, where the smaller symbol gets the smaller code among equal lengths, so the encoder and decoder agree without lengths being sent. Then the 1/2/4/8-entry table is memcpy-doubled to 2^root_bits, and the function returns that full size.

Zero-bit codes need care in the decode paths. DecodeSymbol simply drops 0 bits. SafeDecodeSymbol has an explicit case for available_bits == 0: if the root entry's bits is 0 it returns the symbol, otherwise it reports "need more input". Without that case a stream ending exactly at a single-symbol tree would stall forever. The code-length-code builder has the same degenerate case: when 17 of the 18 symbols have length 0, it fills all 32 entries with a zero-bit code.

Cost: constant time. Brotli spends 4 to 49 bits on such a tree, against far more for lengths.

Reuse it in any format with many tiny alphabets. It also applies to an internal table builder that should short-circuit trivial cases.

Pitfalls: writing entries in natural code order instead of reversed order. Forgetting that equal-length leaves must be ordered by symbol value. Mutating the caller's symbol array is intentional here, so do not assume it is preserved. Mishandling zero-length codes in a peek-then-check decoder. Accepting duplicate symbols.
```

### Symbol-indexed lookup of extra bits and offsets

`c/dec/prefix.c: BrotliDecoderInitCmdLut, kCmdLut; c/dec/decode.c: ReadCommandInternal, CalculateDistanceLut`. After a prefix symbol is decoded, the decoder must recover several fields, each needing extra bits and a base. Precompute one struct per symbol with every field's extra-bit count and offset. Trap: the distance LUT depends on per-metablock parameters and must be rebuilt.

```text
Problem: a Brotli command symbol (704 values) jointly encodes an insert-length code, a copy-length code, and whether the last distance is reused implicitly. Each length code expands to a base offset plus n extra bits. Decoding this arithmetically (cells, bit fields, prefix sums) on every command would put branches and dependent loads into the hottest loop.

The decoder uses CmdLutElement {insert_len_extra_bits, copy_len_extra_bits, int8 distance_code, context, uint16 insert_len_offset, uint16 copy_len_offset}, which is 8 bytes. kCmdLut[704] is either embedded as generated data (prefix_inc.h) or filled at static init by BrotliDecoderInitCmdLut. The generator computes the offset tables as prefix sums of 1 << extra_bits, starting at 0 for insert and 2 for copy. For each symbol, cell = symbol >> 6 is mapped through kCellPos to the high bits of both codes. insert_code = (cell_pos & 0x18) + ((symbol >> 3) & 7) and copy_code = ((cell_pos << 3) & 0x18) + (symbol & 7). distance_code is 0 for the first two cells, meaning reuse the last distance, and -1 otherwise, meaning read one. context is the distance context derived from the copy length: min(copy_len_offset - 2, 3).

ReadCommandInternal then does one table load after ReadSymbol. It sets distance_code and context, selects the distance tree via dist_context_map_slice[context], reads insert extra bits only if the count is nonzero (a predicted-false branch, since most inserts have none) and copy extra bits with BrotliReadBits24, and adds the offsets. In the safe variant, both reads go through SafeReadBits, and on failure the bit reader is restored to the memento saved before the symbol.

Distances use the same idea per metablock. CalculateDistanceLut fills dist_extra_bits[544] and dist_offset[544] from the postfix and direct-code parameters. ReadDistanceInternal then computes offset[code] + (extra << postfix_bits). Codes below 16, which refer to past distances, are handled before the lookup. Block lengths use _kBrotliPrefixCodeRanges[code].{nbits, offset}.

Cost: 5.6 KB static for the command LUT and about 2.7 KB per decoder for the distance LUT. It removes per-symbol arithmetic and turns the decode into lookup, read and add.

Reuse it whenever a decoded symbol expands into fixed (bits, base) pairs: Deflate length and distance codes, JPEG categories, or instruction decoders. Put every field derived from the symbol into the struct, including flags like distance_code, so the hot path does one load.

Pitfalls: letting extra-bit counts exceed what the fast reader guarantees. 24 bits is the maximum for BrotliReadBits24 here, and distances use a 32-bit reader. Forgetting to recompute parameter-dependent LUTs when parameters change. Mixing signed and unsigned in packed fields: distance_code is int8 so that -1 can be stored. Updating side counters such as block_length before a safe read can still fail, then not undoing them.
```

### Unchecked fast path with resumable safe fallback

`c/dec/decode.c: ProcessCommandsInternal, ProcessCommands/SafeProcessCommands, SafeDecodeSymbol, SafeReadSymbol, BrotliCopyPreloadedSymbolsToU8`. Streaming decoders must handle input that ends mid-symbol without per-bit checks. One inline body is compiled twice from a constant safe flag: the fast copy runs only while a slack guard holds, the safe copy decodes from partial bits and rolls back. Trap: side effects done before a rollback.

```text
Problem: a streaming decoder can receive input that ends anywhere, even inside a prefix code. Checking available bits before every peek would slow the common case, where plenty of input is buffered.

Structure: ProcessCommandsInternal(int safe, s) is BROTLI_INLINE and is instantiated by two NOINLINE wrappers, ProcessCommands (safe = 0) and SafeProcessCommands (safe = 1). The caller runs the fast one first and on BROTLI_DECODER_NEEDS_MORE_INPUT runs the safe one on the same state. Macros pick the operation: BROTLI_SAFE(ReadCommand(...)) expands to either the plain call or the Safe##call, and on failure jumps to saveStateAndReturn, which stores pos and the loop counter. The state machine's labels (CommandBegin, CommandInner, ...) are entry points, so either variant can resume.

Fast-path guard: BrotliBitReaderSetInput sets guard_in = end + 1 - BROTLI_FAST_INPUT_SLACK (28 bytes, "162 bits + 7 bytes"). While next_in < guard_in, a whole command's worst case of reads is in bounds. ReadSymbol can then peek 16 bits unconditionally, and DecodeSymbol assumes at least 15 valid bits. The loop checks the guard once per command, not per read.

Safe symbol decode: SafeReadSymbol first tries BrotliSafeGetBits(15). If that fails, SafeDecodeSymbol looks up the table with whatever bits exist; the unknown high bits are garbage. The result is trusted only if the entry's length fits within available_bits. For links, it needs more than 8 bits available, then checks 8 + subtable length. On failure nothing is consumed. SafeReadSymbolCodeLengths uses the same rule and pulls one byte at a time (get_byte) until the entry fits.

Atomicity for multi-part reads: ReadCommandInternal and ReadDistanceInternal save a BrotliBitReaderState memento before the symbol. If a later extra-bits read fails, they restore it. ReadDistance also re-increments block_length[2], which it had already decremented.

Hot literal loop: when the literal context is trivial, the fast path first computes num_steps, the iteration count for which the block-length, ring-buffer and input checks are all known false. BrotliCopyPreloadedSymbolsToU8 bounds input as (guard_in - next_in) * 8 / 15 - 4 symbols, since each takes at most 15 bits. It runs that many iterations with no checks, then a checked remainder. PreloadSymbol/ReadPreloadedSymbol keep the next root entry already loaded, which overlaps the next lookup with the current store.

Cost: code size roughly doubles for the command loop. Speed is the uncapped fast path for nearly all input.

Reuse it for any incremental parser or decoder. Pair it with a slack bound derived from the worst case per iteration.

Pitfalls: a slack constant smaller than the true worst case. Committing state (counters, output position) before every read for that step has succeeded. Trusting a partial-bit lookup without comparing its length to the available bits. Forgetting the zero-available-bits case for zero-length codes. Letting the safe path diverge semantically from the fast path instead of sharing one body.
```


## Brotli: bit readers and writers

### Bit writer using one unaligned 64-bit read-modify-write

`c/enc/write_bits.h: BrotliWriteBits`. Appending up to 56 bits LSB-first at any bit position takes one byte load, a shift, an OR and one unaligned 8-byte store. The trap: this only works if the bits above the cursor are already zero and 8 bytes past the cursor byte can be written.

```text
Problem: an entropy coder writes variable-length codes at arbitrary bit offsets. Writing them one byte at a time needs a loop and branches for every code. BrotliWriteBits has no loop on little-endian targets.

How it works. The cursor is a bit index *pos into a byte array, and bits go into increasing addresses, least significant bit first. On the little-endian branch:
  p = &array[*pos >> 3];
  v = (uint64_t)*p;            // zero-extend the partly filled byte
  v |= bits << (*pos & 7);
  BROTLI_UNALIGNED_STORE64LE(p, v);
  *pos += n_bits;
The partly filled byte is the only memory the function reads. The other 7 bytes of the store come from v, so they get the new bits followed by zeros. Each write therefore zero-fills the bytes ahead of it, and that zero-fill is what makes the next OR correct. The store goes through memcpy, or a packed union on old MIPS, so the compiler emits one unaligned store and there is no aliasing or alignment undefined behaviour.

Invariants. (1) Every bit of *p above the cursor is zero. (2) bits has nothing set at or above n_bits; a DCHECK tests (bits >> n_bits) == 0. (3) n_bits <= 56, also DCHECKed. The comment explains the 56: up to 7 bits may already be in *p, and at least one bit of the 64-bit word has to be left over so the store also zeroes the first byte the next write will read. With 7 old bits plus 57 new ones the store would fill all 8 bytes, and the next call would OR into a byte that was never initialised. (4) The buffer must allow 8 bytes to be written at p even when the code is short, so the caller needs a few bytes of tail slack beyond the logical end.

On big-endian or unknown-endian builds there is a byte loop. It ORs into the first byte, writes whole bytes while 9 or more bits remain, and then explicitly writes *array_pos = 0, which keeps invariant (1) without the wide store.

Cost: one load, shift, OR and store, with no data-dependent branch. The price is the 56-bit limit and the tail slack.

When to reuse: any LSB-first bit packer on little-endian hardware with cheap unaligned stores, such as Deflate, Brotli or custom varint streams. For an MSB-first format, use a big-endian store and shift from the top. Do not use it if the output buffer is shared memory where writing a few bytes past the logical end is visible or racy.

Mistakes people make: letting n_bits reach 64, since shifting by the bit offset then loses the high bits; passing values with stray high bits, because they are ORed straight into later codes; starting on a fresh buffer without zeroing the first byte (see BrotliWriteBitsPrepareStorage); and putting raw bytes in with memcpy without then re-zeroing the next byte, which breaks the zero-ahead invariant.
```

### Keeping the byte at the write cursor zero after memcpy and rewind

`c/enc/write_bits.h: BrotliWriteBitsPrepareStorage; c/enc/compress_fragment.c: RewindBitPosition, EmitUncompressedMetaBlock`. The 64-bit writer ORs into the byte at the cursor and assumes its unwritten bits are zero. Any code that moves the cursor some other way (a fresh buffer, a raw memcpy, a rewind) must restore that, by zeroing the byte or masking off the bits above the new position.

```text
Problem: BrotliWriteBits reads only one byte, the one holding the cursor. Its correctness depends on the unwritten bits of that byte being zero. The writer keeps this true by itself, but some operations move the cursor without going through it.

The code handles three cases.

1. Fresh or byte-aligned storage. BrotliWriteBitsPrepareStorage(pos, array) DCHECKs that pos is byte-aligned and sets array[pos >> 3] = 0. This is the starting state the writer needs.

2. Raw byte copy. EmitUncompressedMetaBlock rounds the cursor up to a byte boundary with (*storage_ix + 7u) & ~7u, then memcpys the payload to &storage[*storage_ix >> 3], adds len << 3 to the cursor, and then writes storage[*storage_ix >> 3] = 0. memcpy copies exactly len bytes and leaves whatever was in the next byte. Without that zeroing store, the next WriteBits would OR new bits into leftover data. brotli_bit_stream.c ends its uncompressed-block path in the same way, with a call to BrotliWriteBitsPrepareStorage.

3. Rewinding to an earlier bit position, for example to throw away a compressed attempt and emit the block uncompressed instead. RewindBitPosition computes bitpos = new_ix & 7 and mask = (1u << bitpos) - 1, ANDs storage[new_ix >> 3] with the mask, and sets the cursor. The bits below the new position are kept and the bits above it are cleared. Bytes after that one do not need clearing, because the next 64-bit store overwrites them and fills them with zeros.

What this guarantees: after any of these operations the stream is in the same state BrotliWriteBits leaves behind. Every bit at or above the cursor, within the byte the next write reads, is zero.

Cost: one byte store, or one AND, per operation.

When to reuse: whenever a bit writer depends on the destination being pre-zeroed and you also mix in byte-level copies, rewinds or buffer reuse. The rule to remember is that whatever moves the cursor without using the writer must fix up the byte the writer will read next. Bytes beyond it are handled by the writer's wide store.

Mistakes people make: zeroing the byte before the memcpy, so the copy then overwrites the cleared cursor byte; rewinding by changing only the index; masking with the old cursor's offset instead of the new one; and assuming a calloc'd buffer is enough, which fails once the buffer is reused for a second block or a rewind leaves stale high bits.
```

### Refilling a bit accumulator in whole words

`c/dec/bit_reader.h: BrotliFillBitWindow, BrotliBitReaderLoadBits`. Refill the decoder's register-wide accumulator by loading 8 (or 4) unaligned bytes and ORing them in above the valid bits. Advance by only 7 or 6 bytes so no bits are lost. Bits above the valid count must be zero or the stream's real next bits; a stale bit corrupts the result silently.

```text
Problem: a Huffman decoder wants at least about 15 to 24 valid bits before each symbol, and checking and loading one byte at a time is slow. BrotliFillBitWindow refills with a single load.

State: val_ holds the bits, consumed from the bottom, and bit_pos_ counts how many low bits of val_ are valid. next_in points at the first byte that has not been loaded.

The refill branches on whether n_bits is a compile-time constant, using BROTLI_IS_CONSTANT (__builtin_constant_p), so each call site compiles down to one branch:
- n_bits <= 8: if bit_pos <= 8, load 64 bits little-endian at next_in and OR them in at offset bit_pos. bit_pos += 56, next_in += 7.
- n_bits <= 16: if bit_pos <= 16, OR in the 64-bit load. bit_pos += 48, next_in += 6.
- otherwise: if bit_pos <= 32, OR in a 32-bit load. bit_pos += 32, next_in += 4.
The 32-bit build does the same with 24- and 16-bit chunks. A refill only happens when it fits: bit_pos + 56 <= 64, for example.

Why it advances by 7 and not 8 bytes. After new_bits << offset, part of the loaded word lies above the claimed count. Those bits are the real stream bits of the next bytes. The next refill loads those same bytes again and ORs the same values over them. LoadBits states this with a DCHECK: within the claimed count, val_ must have no bit at or above offset that is clear in new_bits. So the invariant is that bits above bit_pos_ are either zero or equal to the true upcoming stream. OR with the same data changes nothing, so the reader never needs a mask on refill.

That invariant is why BrotliBitReaderNormalize exists. When the decoder skips bytes without passing them through val_ (BrotliCopyBytes and BrotliDropBytes for uncompressed blocks), any high bits left over would describe skipped data. Normalize clears everything above bit_pos_; the comment calls these "spectre bits".

Preconditions: the caller must have checked there are enough bytes ahead of next_in, since the load reads 8 bytes even when it claims 6 (see the guard_in entry). The header comment also asks for at least one bit already in the accumulator. BrotliWarmupBitReader provides that, and when unaligned reads are slow it also pulls bytes until next_in is aligned.

Cost: one load, shift and OR, and one predictable branch per refill. Because a refill brings in 48 to 56 bits, several symbols can be decoded between refills.

When to reuse: any LSB-first bit reader on a 64-bit machine. For MSB-first streams, use big-endian loads and shift the other way.

Mistakes people make: advancing by 8 bytes after ORing at offset > 0, which loses the top bits; refilling without testing bit_pos first, which overflows the register; leaving stale bits after a byte-level skip; and treating the refill as bounds-checked when it is not.
```

### Guard pointer: one bounds check covers a whole fast-path step

`c/dec/bit_reader.h: BrotliBitReaderSetInput, BrotliCheckInputAmount, BROTLI_FAST_INPUT_SLACK; c/dec/decode.c: BrotliCopyPreloadedSymbolsToU8`. When the input is set, compute guard_in = end + 1 - 28 (BROTLI_FAST_INPUT_SLACK). One pointer compare then proves that enough bytes remain for a whole command decoded with unchecked refills. Set the guard to the start of the input when it is shorter than the slack, or the subtraction wraps.

```text
Problem: the unchecked refills read up to 8 bytes at a time, and decoding one command can take several refills: a symbol, extra bits, a distance and more. A bounds check on every refill costs too much.

How it works. BrotliBitReaderSetInput stores next_in and last_in = next_in + avail_in, then computes the guard:
  if (avail_in + 1 > BROTLI_FAST_INPUT_SLACK)
    guard_in = next_in + (avail_in + 1 - SLACK);
  else
    guard_in = next_in;
BrotliCheckInputAmount is just next_in < guard_in, which means at least SLACK (28) bytes remain past next_in. The constant's comment gives where it comes from: "162 bits + 7 bytes". That is the most bits one fast step can consume, plus the over-read of a 64-bit load. In the short-input case, guard_in == next_in, so the check is always false and the caller goes straight to the safe path. Writing the subtraction this way also avoids building a pointer before the start of the buffer.

Use in ProcessCommandsInternal. In the fast instance, CheckInputAmount is tested once at CommandBegin. The reads that follow use plain ReadSymbol and BrotliReadBits24/32 with no checks.

Loop bound computed in advance. BrotliCopyPreloadedSymbolsToU8 goes further. It converts the guard distance into a number of symbols it can decode with no check at all: new_lim = (guard_in - next_in) * 8 / 15, because a symbol is at most 15 bits, minus kMaximalOverread = 4, clamped to >= 0 and to the caller's limit. It runs that many iterations unchecked (only a DCHECK remains), then continues one at a time with while (BrotliCheckInputAmount(br) && copies < limit). The tight literal loop then has no input test at all.

What this guarantees: in fast mode no load ever reads past last_in. The program stays memory-safe as long as SLACK really bounds the worst-case consumption of one step.

Cost: one compare per step. The last up to 27 bytes of every input chunk are always decoded on the slow path.

When to reuse: any decoder that has a provable maximum consumption per iteration (Huffman, LZ77, varints). Compute the guard once per input buffer, not on every iteration.

Mistakes people make: deriving SLACK from the average step instead of the worst one; forgetting the over-read of the wide load (the 7 bytes); computing end - SLACK on a short buffer and getting a pointer before the buffer; reusing an old guard after the input changes; and using <= where < is needed, which is off by one.
```

### One function body compiled twice, unchecked first and checked after

`c/dec/decode.c: ProcessCommandsInternal, ProcessCommands, SafeProcessCommands, BROTLI_SAFE`. Write the decode loop once with a constant `int safe` parameter and inline it into two NOINLINE wrappers to get an unchecked copy and a checked, resumable copy. Run the fast one until it reports it is short of input, then the safe one. The trap: the fast path must leave state the safe path can resume from.

```text
Problem: you want an unchecked inner loop for speed, and a careful version that can stop at any byte when input runs out. Keeping two hand-written copies in sync is a source of bugs.

How it works. ProcessCommandsInternal(int safe, s) is BROTLI_INLINE. ProcessCommands calls it with 0 and SafeProcessCommands with 1, and both wrappers are BROTLI_NOINLINE. The compiler propagates the constant into each copy and removes the branches that copy cannot take. Inside, the code switches on safe:
- The BROTLI_SAFE(METHOD) macro expands to if (safe) { if (!SafeMETHOD) { result = NEEDS_MORE_INPUT; goto saveStateAndReturn; } } else { METHOD; }. The fast version ignores the return value; the comment says the result is ignored in unsafe execution because input is guaranteed.
- BROTLI_SAFE_WITH_STATUS does the same for functions that return an error code.
- CheckInputAmount(safe, br) returns TRUE for the safe version and the guard check for the fast one.
- PreloadSymbol(safe, ...) does nothing in safe mode, which uses SafeReadSymbol for each literal instead.
The caller in BrotliDecoderDecompressStream does:
  result = ProcessCommands(s);
  if (result == NEEDS_MORE_INPUT) result = SafeProcessCommands(s);

Resumability. The function is a state machine that uses goto labels (CommandBegin, CommandInner, CommandPostDecodeLiterals, ...). On entry it dispatches on s->state. Every exit goes through saveStateAndReturn, which stores pos and the loop counter. When the fast version sees the guard fail at CommandBegin, it sets s->state = COMMAND_BEGIN before returning. The safe version then resumes on exactly the command where the fast one stopped. The safe version keeps s->state current at each label, so it can resume at a finer point.

The same pattern on a smaller scale: ReadSymbolCodeLengths checks the guard every iteration. On failure it writes its locals (symbol, repeat, space, ...) back into the arena, and the caller then runs SafeReadSymbolCodeLengths, which carries on from those fields.

Cost: twice the code size for the hot function. The safe path runs only near the end of each input chunk, so its slowness barely matters.

When to reuse: streaming parsers and decoders where nearly all of the work happens far from the end of the buffer. The "generic body plus constant flag" approach also works with C++ templates or Rust const generics.

Mistakes people make: letting the fast version stop in the middle of a command without recording where; forgetting that the fast version's return values are ignored, so a Safe function must return FALSE only for lack of input, never for a format error; marking the wrappers inline, which merges the two copies again; and testing only with large inputs, so the safe path and the handoff between the paths never run.
```

### Bit reader snapshot for all-or-nothing multi-field reads

`c/dec/bit_reader.h: BrotliBitReaderSaveState, BrotliBitReaderRestoreState; c/dec/bit_reader.c: BrotliSafeReadBits32Slow; c/dec/decode.c: ReadCommandInternal`. A logical item such as a symbol plus its extra bits may run out of input halfway. Save the reader's value, bit count and position first, and restore them if any part fails, so the next attempt starts cleanly. The trap: side effects outside the reader must be undone too.

```text
Problem: in the safe path, a command is a Huffman symbol followed by one or two groups of extra bits. If the symbol decodes but the extra bits are not available yet, the decoder cannot just return. The next call would read the extra bits without knowing which symbol they belong to, unless the decoder keeps more intermediate state.

Technique: a small memento. BrotliBitReaderState holds val_, bit_pos_, next_in and avail_in. SaveState copies them and computes avail_in as last_in - next_in. RestoreState copies the first three back and then calls BrotliBitReaderSetInput(to, next_in, avail_in), which rebuilds last_in and guard_in. Storing a length and not end pointers means the derived pointers are always recomputed consistently.

Use in ReadCommandInternal (safe branch):
  SaveState(br, &memento);
  if (!SafeReadSymbol(...)) return FALSE;   // nothing consumed
  ... look up kCmdLut ...
  if (!SafeReadBits(insert extra) || !SafeReadBits(copy extra)) {
    RestoreState(br, &memento); return FALSE;
  }
The early return after a failed symbol read does not restore, because SafeReadSymbol drops bits only when it succeeds. ReadDistanceInternal follows the same pattern. It also undoes a side effect it has already made: it decremented block_length[2], so before restoring it does ++s->block_length[2]. DecodeBlockTypeAndLength resets substate_read_block_length when it restores. BrotliSafeReadBits32Slow uses the memento to make a 32-bit read on a 32-bit register (16 bits, then n-16 bits) all-or-nothing.

Why it is correct: the input buffer is not changed by reading, so restoring the cursor and the accumulator is a full rollback of the reader. Bytes that were pulled into val_ go back to being unread input.

Cost: copying four words per transaction, and on failure re-decoding the prefix later. Only the safe path does this.

When to reuse: incremental parsers that receive input in chunks and want each read to be all-or-nothing without a per-field state machine. It fits well when one item is small, so re-parsing it is cheap.

Mistakes people make: restoring the reader but not the counters, sub-states or outputs changed in between; caching end and guard pointers in the snapshot, which go stale if the buffer behind them was swapped; taking the snapshot after the first read; and using this for items that can be very large, which makes the work quadratic.
```

### Peek the unmasked accumulator, then drop what the code used

`c/dec/bit_reader.h: BrotliGetBitsUnmasked, BrotliDropBits, BrotliTakeBits; c/dec/decode.c: DecodeSymbol, ReadPreloadedSymbol`. Decode a Huffman symbol by peeking at the raw accumulator (at least 15 valid bits), indexing a first-level table with the low 8 bits and, for long codes, a second-level table with the next bits, then shifting out the code length. Bits above the valid count are garbage, so every use must mask.

```text
Problem: a canonical Huffman code does not tell you its length until you have decoded it, and a bit-by-bit tree walk is slow.

Primitives. BrotliGetBitsUnmasked returns val_ as it is. BrotliDropBits(n) does bit_pos_ -= n; val_ >>= n. BrotliTakeBits masks with BitMask(n), then drops. Peeking without a mask is cheap, and each consumer masks only the field it actually indexes with.

Two-level decode (DecodeSymbol). The caller passes bits, which must hold at least 15 valid bits (BROTLI_HUFFMAN_MAX_CODE_LENGTH). ReadSymbol gets them from BrotliGet16BitsUnmasked, which fills the window and peeks.
1. Index the root table with bits & HUFFMAN_TABLE_MASK (8 bits; PreloadSymbol's comment says it "peeks 8 bits").
2. If that entry's bit count is greater than the table width, the entry links to a sub-table. Its value is the sub-table offset, and its bits minus 8 is the width of the sub-table index. Drop 8 bits, then index again with value + ((bits >> 8) & BitMask(nbits)). This uses the same peeked word, with no second refill.
3. Drop the final entry's bit count and return its value.
Each table entry packs the code length and the symbol, so one load answers both "how many bits" and "which symbol".

Software pipelining (ReadPreloadedSymbol). For literal runs, PreloadSymbol does the root lookup for the next symbol ahead of time and keeps the entry's bits and value in registers. ReadPreloadedSymbol consumes them: in the common short-code case it drops bits and returns value, and on the rare long-code path (BROTLI_PREDICT_FALSE) it peeks 16 bits and does the second-level lookup. It then preloads the next root entry straight away, which overlaps the table-load latency with storing the current symbol.

Safe variant. SafeReadSymbol first tries BrotliSafeGetBits(br, 15, &val). If that works, it runs the same fast DecodeSymbol. Otherwise it calls the NOINLINE SafeDecodeSymbol, which compares available_bits with each level's needs. It drops bits only after the whole code is known to be present, so a failure consumes nothing, which the memento pattern depends on. It also deals with a table whose root entry has 0 bits (single-symbol code) when no bits are available.

Cost: one or two table loads and one or two shifts per symbol. Table size is 2^8 entries plus the sub-tables.

When to reuse: any table-driven prefix-code decoder (Deflate, JPEG, Brotli). Pick the root width to balance cache footprint against how often codes go to the second level.

Mistakes people make: peeking without ensuring the maximum code length of valid bits; masking the second index with the full 15-bit mask and not the sub-table width; refilling between the two levels and invalidating the peeked word; and dropping bits speculatively in the safe path.
```

### Bit masks: shift expression when cheap, lookup table otherwise

`c/dec/bit_reader.h: BitMask; c/dec/bit_reader.c: kBrotliBitMask; c/dec/bit_reader.h: BrotliBitReaderNormalize`. Return ~(~0 << n) when n is a compile-time constant or the CPU has a bitfield-extract instruction, and read a 33-entry table otherwise. Both avoid (1 << n) - 1 overflowing at full register width, but the shift form still has undefined behaviour when n equals the register width.

```text
Problem: extracting the low n bits for a variable n is a hot operation in a bit reader. The obvious (1 << n) - 1 is undefined in C when n equals the type width, and on some cores a variable shift followed by AND is slower than a load.

How BitMask chooses:
  if (BROTLI_IS_CONSTANT(n) || BROTLI_HAS_UBFX)
    return ~(~((brotli_reg_t)0) << n);
  else
    return kBrotliBitMask[n];
BROTLI_IS_CONSTANT wraps __builtin_constant_p. For a constant n the expression folds to an immediate. BROTLI_HAS_UBFX is true on ARMv7 and ARMv8, where the comment notes that "mask after shift" becomes a single unsigned bitfield-extract instruction. On other targets with a variable n, the code reads kBrotliBitMask, a table of 33 entries (0x0 to 0xFFFFFFFF) declared with BROTLI_MODEL("small") so it can be placed in a small data section. One indexed load is predictable and has no dependence on the shifter.

Range: the table covers n from 0 to 32, which matches the largest read the API allows (BrotliReadBits32 / SafeReadBits32 DCHECK n_bits <= 32). On a 64-bit register, ~(~0 << 32) is well defined. Indexing the table with n > 32 reads out of bounds, and the shift form with n == 64 is undefined behaviour.

A related guard. BrotliBitReaderNormalize clears the bits above bit_pos_ with val_ &= ((brotli_reg_t)1 << bit_pos_) - 1, but only when bit_pos_ < register width. When the accumulator is full, nothing above it needs clearing, and the shift would be undefined. Any variable-width mask needs this kind of check.

Cost: zero to one instruction for constants and on ARM, one L1 load elsewhere.

When to reuse: bit readers, bitfield unpackers and hash-table index masking with a variable width. Benchmark before adding the table on modern x86. BMI2 has BZHI, which does the same job without a table.

Mistakes people make: writing (1u << n) - 1 with a 32-bit literal and n == 32; forgetting the cast to the register type before ~0 << n, which masks at int width; letting the table be indexed with an unvalidated n read from the stream; and assuming __builtin_constant_p is available on every compiler (the macro falls back to false).
```

### Returning unused whole bytes from the accumulator to the caller

`c/dec/bit_reader.h: BrotliBitReaderUnload, BrotliJumpToByteBoundary, BrotliCopyBytes; c/dec/decode.c: BrotliDecoderDecompressStream`. Because the reader reads ahead by whole words, its accumulator may hold bytes the caller still owns. On exit, move next_in back by bit_pos/8 bytes and clear the stale high bits, so at most 7 bits stay inside. This is only valid if those bytes came from the caller's current buffer.

```text
Problem: a streaming decoder that refills 4 to 8 bytes at a time may finish (or pause for more output) while a few unread bytes sit in its register. The API invariant above BrotliDecoderDecompressStream says that on success the decoder returns all unused data to the input buffer, and that when it needs more output it holds no more than 7 bits, so the client can swap input buffers safely.

How BrotliBitReaderUnload works:
  unused_bytes = bit_pos_ >> 3;
  next_in -= unused_bytes;
  bit_pos_ -= unused_bytes * 8;
  BrotliBitReaderNormalize(br);
The bytes in the accumulator are always the bytes just before next_in, loaded in order. Stepping the pointer back therefore makes them unread again, and only the leftover bit fragment (fewer than 8 bits) stays in val_. Normalize then clears everything above bit_pos_, so the bits that were given back cannot reappear when the reader later ORs in new loads. The decoder uses this only when the last iteration read straight from the caller's stream (buffer_length == 0). It then reports next_in and avail_in = last_in - next_in to the caller.

Related byte-level operations:
- BrotliJumpToByteBoundary takes bit_pos_ & 7 padding bits, normalizes, and returns whether the padding was zero. This is where the format's "padding must be zero" check happens.
- BrotliCopyBytes, used for uncompressed blocks, first takes whole bytes out of the accumulator 8 bits at a time, normalizes, then memcpys the rest directly from next_in and moves on with BrotliDropBytes. BrotliDropBytes DCHECKs that bit_pos_ == 0 and val_ == 0, so bytes are never skipped while the accumulator still holds data.

Cost: a few arithmetic operations at exit or at a byte-boundary transition.

When to reuse: any read-ahead bit reader under a streaming API where the caller owns the input buffer and expects to get back exactly the bytes that were not consumed (container formats, concatenated streams, a decoder handing off to another parser).

Mistakes people make: unloading after the bits came from an internal copy buffer, which moves the pointer back into memory the caller does not own (Brotli avoids this by resetting buffer_length instead); forgetting Normalize, so the stale bits come back ORed into the next load; giving back fractional bytes; and skipping bytes with memcpy while bits are still in the accumulator.
```

### Joining input chunks with a tiny buffer grown one byte at a time

`c/dec/decode.c: BrotliDecoderDecompressStream (buffer_length handling)`. When a read cannot finish at the end of one input chunk, copy the few leftover bytes into a small internal buffer. On the next call, add caller bytes to it one at a time and retry until the read finishes, then switch back to the caller's buffer. Adding more than one byte at once would over-consume input.

```text
Problem: the caller may give input in arbitrary pieces, even one byte at a time. A single read such as a Huffman symbol plus extra bits may span two pieces. The decoder must not keep pointers into the caller's previous buffer. Its stated invariant is that "needs more input" means every given byte was consumed, so the client can reuse its buffer. It also must not take more of the new chunk than it needs, because it must be able to hand unused bytes back.

How the code does it.
1. Saving the tail. When a step returns NEEDS_MORE_INPUT while reading straight from the caller's stream (buffer_length == 0), the decoder sets *next_in = br->next_in, *available_in = last_in - next_in, copies those remaining bytes into s->buffer.u8, and reports them as consumed. Because of the slack guard, the safe path has already consumed everything it could, so this tail is short.
2. Resuming. On the next call with buffer_length != 0, the bit reader is pointed at the internal buffer (BrotliBitReaderSetInput(br, buffer, buffer_length)) and result starts as NEEDS_MORE_INPUT, so the main loop goes first to the refill logic.
3. Growing one byte at a time. In that logic: if br->next_in == br->last_in, the buffered bytes have all been consumed, and the code comment says the accumulator then holds fewer than 8 bits. It clears buffer_length and points the reader at the caller's stream again. Otherwise, if the caller has input, it appends exactly one byte (DCHECK buffer_length < 8), points the reader at the buffer again, advances the caller's pointer by one and retries. If the caller has no input, it breaks out and asks for more.
4. On a non-input result (an error or needing more output) while using the buffer, it just resets buffer_length. Unload is used only on the stream path, so the reader never moves back into a buffer the caller does not own.

Why one byte at a time: the decoder cannot tell in advance how many bytes the read needs. Taking just enough means that when the read succeeds, at most a partial byte of caller data is inside the reader, and the caller's pointer is correct. Each retry restarts from the buffer start. That relies on the failed safe reads having left the buffered bytes unconsumed (they restore their snapshot or consume nothing). This last point is my reading of the code, not something stated in it.

Cost: the decode step is retried once per added byte. That only happens at chunk boundaries and for at most a handful of bytes.

When to reuse: streaming decoders with an all-or-nothing safe path that must accept any chunk sizes and keep exact consumption accounting.

Mistakes people make: copying a large block of the new chunk into the buffer and over-consuming; keeping a pointer into the old caller buffer; calling Unload while reading from the internal buffer; and not testing with 1-byte input chunks.
```


## Brotli: symbols, extra bits and cost estimates

### Log-bucketed length prefix codes with base and extra-bit tables

`c/enc/command.h: GetInsertLengthCode, GetCopyLengthCode (tables kBrotliInsBase/kBrotliInsExtra in c/enc/command.c)`. Problem: entropy-code lengths from 0 up to millions with a 24-symbol alphabet. Trick: exact codes for small values, two codes per octave, then one per octave, computed with Log2Floor and a shift; the remainder becomes extra bits. Trap: the encoder formulas and the base table must agree at every boundary.

```text
A Huffman alphabet cannot have one symbol for every possible length. Brotli splits each length into a prefix code, which is entropy coded, and a raw remainder of known width (the extra bits). The prefix code fixes an interval [base, base + 2^extra). Small values, which are common, get narrow intervals. Large values, which are rare, share wide ones.

GetInsertLengthCode has four regimes. For lengths 0..5 the code is the length itself, with no extra bits. For 6..129 it uses two codes per power of two. Let x = len - 2 and nbits = floor(log2 x) - 1. The code is 2*nbits + (x >> nbits) + 2. Since x >> nbits is always 2 or 3 (the top two bits of x), the second-highest bit picks the lower or upper half of the octave. For 130..2113 there is one code per octave: floor(log2(len - 66)) + 10. Above that, three fixed codes cover very wide ranges with 12, 14 and 24 extra bits. GetCopyLengthCode follows the same scheme, offset by the minimum copy length of 2: copylen - 2 below 10, then the bias 6, then 70.

The decoder side, and the writer of the extra bits, never recompute the formula. They read kBrotliInsBase[code] and kBrotliInsExtra[code], and the extra value is len - base. The arithmetic only finds the code quickly. The tables define the format. Log2FloorNonZero compiles to a bit-scan instruction when one is available, so finding a code costs a few compares, one BSR, a shift and an add.

The Command struct packs related data in the same spirit. copy_len_ keeps the true copy length in its low 25 bits and a signed 7-bit delta in its high 7 bits. The delta is the difference between the length that is coded and the length that is copied (it is used for dictionary references). InitCommand stores the delta as (uint8_t)((int8_t)copylen_code_delta) shifted left by 25, and its comment says it uses honest casts rather than relying on how signed integers are represented. CommandCopyLenCode reverses this: it sign-extends the delta by copying bit 6 into bit 7 (modifier | ((modifier & 0x40) << 1)), then casts through int8_t.

Reuse this whenever an integer has a heavy-tailed distribution and you entropy-code it: match lengths, run lengths, deltas, sizes. Choose how fine the buckets are per regime. Two codes per octave work well where the distribution is still steep. One code per octave, or one giant bucket, is enough for the tail.

Mistakes to avoid. Off-by-one at the regime boundaries: the base table must make the intervals contiguous, and the formula's thresholds (6, 130, 2114, 6210, 22594) must equal the base entries. Test every boundary value, plus value - 1, as a round trip through the code, base and extra. Calling a log2-floor helper on 0 is undefined here, which is why the code subtracts a bias that keeps the argument at least 4 in the middle regime. Finally, extra bits are not free: a cost model must add kBrotliInsExtra[code] to the cost of the symbol.
```

### Packing a small lookup table into an integer constant

`c/enc/command.h: CombineLengthCodes (constant 0x520D40)`. Problem: map a 3x3 grid of insert/copy length classes to irregular base offsets in the 704-symbol command alphabet without a table. Trick: store the 2-bit corrections in one integer, pre-shifted, and extract them with a shift and a mask. Trap: the source comment gets one correction value wrong; only the constant is right.

```text
Brotli codes the insert length and the copy length as one joint symbol. The low 6 bits of the command code are the low 3 bits of each length code (bits64 = (copycode & 7) | ((inscode & 7) << 3)). The high part selects a 64-symbol cell from the high bits of both codes. Codes 0..127 are a special region meaning 'reuse the last distance'. They are used only when the distance code is 0, inscode < 8 and copycode < 16. Then the result is bits64, or bits64 | 64 for copycodes 8..15. Folding the distance-reuse flag into the joint symbol saves coding a distance for very common commands.

For the general case, index = (copycode >> 3) + 3 * (inscode >> 3) ranges over 0..8. The specification assigns the cells K*64 with K = [2,3,6,4,5,8,7,9,10]. That ordering is irregular, but K - (index + 1) is always 0..3, so it fits in 2 bits. The code computes offset = 2*index. It shifts the magic constant right by offset and masks with 0xC0, which yields D*64 directly because each D was stored pre-shifted by 6 bits. Then it adds index*64 (offset << 5) and 64. So the final multiply by 64 disappears, and the whole lookup is about five integer operations with no memory access.

If you decode 0x520D40 two bits at a time, starting at bit 6, the corrections are D = [1,1,3,0,0,2,0,1,1], which gives K = [2,3,6,4,5,8,7,9,10] as required. The comment above the code lists the last D as 2, but 10 - 9 = 1, and the constant correctly holds 1. This is the classic hazard of the technique: the human-readable derivation and the opaque constant can disagree, and only one of them is executed.

When to reuse: tiny tables (a few dozen bits) on a hot path, especially when the entries are small corrections to a regular formula. Keeping the regular part in arithmetic and only the irregular residue in bits keeps the constant small enough for a 32- or 64-bit literal. Store each entry already shifted to where you need it, so one AND both extracts and scales it.

When not to: if the table is larger than a machine word, or the code is not hot. An ordinary static array is clearer and almost as fast when it stays in L1.

Pitfalls: shifting by an amount at least the width of the type is undefined in C, so bound the index. Keep a unit test that checks the packed lookup against the explicit table for every index, rather than trusting a comment.
```

### Parameterized distance prefix codes with postfix and direct codes

`c/enc/command.h: PrefixEncodeCopyDistance, CommandRestoreDistanceCode; c/enc/metablock.c: ComputeDistanceCost, BrotliBuildMetaBlock`. Problem: code distances whose low bits can be structured (strides) while keeping log-bucketed coding. Trick: shift the value so every bucket is well formed, split it into bucket, half bit, postfix and extra bits, and keep the extra-bit count in the high bits of the code. Trap: re-encode only from the restored distance.

```text
Brotli distances use two format parameters. NDIRECT is the number of small distances that get their own symbol. NPOSTFIX is the number of low bits that go into the prefix symbol instead of the extra bits, so data with a fixed stride (say 4-byte records) has its alignment entropy coded. The first 16 symbols are special 'recent distance' codes.

PrefixEncodeCopyDistance takes the intermediate code (a special code, or the distance plus 15). If it is below 16 + ndirect, the symbol is the value itself, with no extra bits. Otherwise it forms dist = (1 << (npostfix + 2)) + (code - 16 - ndirect). This bias keeps dist at least 4 << npostfix, so the bucket is always at least npostfix + 1 and every bucket has at least one extra bit. Then bucket = floor(log2 dist) - 1. prefix = (dist >> bucket) & 1 is the bit just below the top bit, which gives two codes per octave. postfix = dist & ((1 << npostfix) - 1). nbits = bucket - npostfix. The symbol is 16 + ndirect + ((2*(nbits-1) + prefix) << npostfix) + postfix, and the extra value is (dist - ((2 + prefix) << bucket)) >> npostfix.

The result is stored as one 16-bit value: the symbol in the low 10 bits and nbits in the high 6. Anything that needs the extra-bit cost or count reads dist_prefix_ >> 10 instead of a table. ComputeDistanceCost does exactly that: it adds the symbols to a histogram and sums dist_prefix >> 10 as the extra bits.

CommandRestoreDistanceCode inverts the mapping. hcode = (symbol - 16 - ndirect) >> npostfix and lcode = the low npostfix bits. offset = ((2 + (hcode & 1)) << nbits) - 4. The original code is ((offset + extra) << npostfix) + lcode + ndirect + 16.

BrotliBuildMetaBlock uses the pair to choose parameters by measurement. For each npostfix it scans ndirect upward and estimates the total cost (BrotliPopulationCost of the distance histogram plus the extra bits). It breaks out as soon as the cost rises, and starts the next npostfix scan from about half of where the last one stopped. A configuration that cannot represent the largest distance is rejected (ComputeDistanceCost returns false). Then RecomputeDistancePrefixes re-encodes every command that has an explicit distance (cmd_prefix_ >= 128) from the restored code.

Reuse this when you control a value code and the data may have periodic low bits: offsets in structured binaries, table strides, aligned pointers. Keeping derived facts such as the extra-bit count inside the stored code saves table lookups in cost loops.

Pitfalls: never re-encode from the old symbol and extra bits directly under new parameters. Always restore the plain distance first. Without the bias, small distances in the general branch give nbits = 0 and malformed buckets. Commands whose distance is implicit (cmd_prefix_ < 128) must be skipped when re-encoding.
```

### Two-table OR lookup for context IDs from previous bytes

`c/common/context.h: BROTLI_CONTEXT, BROTLI_CONTEXT_LUT (table _kBrotliContextLookupTable in c/common/context.c)`. Problem: map the previous two bytes to a 6-bit literal context under four different models, quickly and without branches. Trick: one 2048-byte table, 512 bytes per mode, whose last-byte and second-last-byte halves fill disjoint bit fields that combine with OR. Trap: overlapping fields silently corrupt contexts.

```text
Brotli predicts each literal from a context, a 6-bit value computed from the two preceding bytes p1 (last) and p2 (second last). There are four context modes: LSB6 (low 6 bits of p1), MSB6 (high 6 bits of p1), UTF8 (character classes of p1 and p2) and SIGNED (magnitude classes of both bytes, as for signed integers). Encoder and decoder must compute the same context for every literal, so the operation sits on the hottest path.

The design reduces every mode to the same two loads and one OR: context = lut[p1] | lut[256 + p2]. Each mode owns a 512-byte slice of the shared table. BROTLI_CONTEXT_LUT(mode) is &table[mode << 9], so a mode switch is pointer arithmetic, not a branch. Within a slice, the first 256 entries hold p1's contribution and the next 256 hold p2's. The contributions are designed to occupy disjoint bits. For LSB6 and MSB6 the p2 half is all zeros. For SIGNED the p1 entries are 3-bit classes pre-shifted left by 3 (the source says 'same as the above values shifted by 3 bits'), and p2 supplies classes 0..7 in the low 3 bits. For UTF8 with ASCII inputs the result is 4*class(p1) + class(p2): the p1 half stores multiples of 4 (tab, newline and carriage return map to 4, for example), and the p2 half stores 0..3. For non-ASCII bytes the table encodes rules for UTF-8 lead and continuation bytes, sending them to contexts 0..3 to signal whether a continuation byte comes next.

The encoder uses the same macro. For example, the greedy metablock builder computes BROTLI_CONTEXT(prev_byte, prev_byte2, literal_context_lut) per literal and indexes a static context map with the result. The output range is fixed at 64 contexts (BROTLI_LITERAL_CONTEXT_BITS), so histograms can be laid out as block_type * 64 + context.

Reuse this for any small context function of several small inputs where the function separates into independent fields: a pixel predictor class from neighbors, a token class from the previous characters, a state from two flags. Precompute each input's field into its own table and combine with OR (or ADD when fields might carry). One table per mode, chosen by pointer, removes mode dispatch from inner loops.

Costs: 2 KiB of read-only data, which stays in L1 under heavy use; two dependent byte loads per literal.

Pitfalls: if the two halves ever set the same bit, OR quietly merges distinct contexts, and nothing fails except compression. Check disjointness with a test that enumerates all 65536 (p1, p2) pairs against a reference function. Encoder and decoder must share the identical table. Brotli keeps it in common/ for this reason. Remember too that p1 and p2 must be updated after copies, not only after literals: the metablock code reloads them from the ring buffer after each copy.
```

### Estimating Huffman code cost without building the code

`c/enc/bit_cost_inc.h: BrotliPopulationCost`. Problem: clustering and splitting need the encoded size of thousands of candidate histograms. Trick: exact closed forms for up to four symbols; otherwise Shannon bits plus a modeled header from rounded code depths and zero-run codes. Trap: forgetting the header cost makes merging look worse and splitting look better than reality.

```text
Merge and split decisions compare 'data coded with code A plus header A' against alternatives, and they do it far too often to run a real Huffman construction and serialize the tree. BrotliPopulationCost returns an estimate in bits of the histogram's payload plus the cost of describing its code. It is cheap enough to call inside quadratic clustering loops.

It finds the nonzero symbols first and stops counting after five. An empty histogram or a single symbol costs a fixed 12 bits: a Brotli 'simple' code needs no data bits. Two symbols cost 20 + total_count, at one bit each. Three symbols use depths 1, 2, 2, so the payload is 2*(h0+h1+h2) - max, because the most frequent symbol gets the 1-bit code; the header is 28. Four symbols allow two tree shapes: 2,2,2,2 or 1,2,3,3. After sorting the counts in descending order, the formula 3*(h2+h3) + 2*(h0+h1) - max(h2+h3, h0) takes the cheaper shape automatically. If h0 >= h2+h3 it equals h0 + 2*h1 + 3*(h2+h3). Otherwise it equals 2*sum. The header is 37.

For larger alphabets it computes in a single pass. The payload term is count * (log2(total) - log2(count)). At the same time it guesses each symbol's code length as round(-log2 p), capped at 15, records it in a histogram of code lengths, and tracks the maximum. Runs of zero counts mimic how Brotli codes code lengths. A run shorter than 3 adds that many length-0 entries. A longer run adds repeat-zero codes (symbol 17) and 3 extra bits each, looping reps -= 2 and then reps >>= 3. A trailing zero run is free, since it is implied. Finally the header estimate adds 18 + 2*max_depth and the Shannon entropy of the code-length histogram (BrotliBitsEntropy).

Cost: O(alphabet) with FastLog2 calls, no allocation and no sorting except four elements.

Reuse this in any encoder that must choose between entropy-coding alternatives: block splitting, context clustering, parameter search (Brotli also uses it to compare distance-parameter settings). The pattern is: exact formulas for degenerate cases, entropy plus a model of the side information for the rest.

Pitfalls: pure Shannon entropy ignores the header, so a clusterer would never merge small histograms and would over-split. Real codes need at least one bit per symbol, so a two-symbol skewed histogram is not near 0 bits. The constants model one particular header format; port the structure, but recalibrate the numbers for your format. The estimate is meant for comparisons and is not exact.
```

### Entropy via sum·log(sum) minus Σ c·log c and a FastLog2 table

`c/enc/bit_cost.c: BrotliBitsEntropy; c/enc/fast_log.h: FastLog2, Log2FloorNonZero`. Problem: compute the Shannon bits of a histogram without divisions or probability normalization, at high frequency. Trick: total·log2(total) − Σ count·log2(count), with log2 of small integers from a table where log2(0)=0. Trap: the true entropy can drop below one bit per symbol, which no prefix code achieves.

```text
The number of bits needed to code a histogram with an ideal entropy coder is Σ c_i · log2(T / c_i), where T = Σ c_i. Expanding the logarithm gives T·log2 T − Σ c_i·log2 c_i. That form needs no division, works directly on integer counts, and needs only logarithms of integers.

BrotliBitsEntropy evaluates exactly that. It accumulates sum and retval -= p * FastLog2(p) over the population, then adds sum * FastLog2(sum). The loop is unrolled by two. For odd sizes it jumps with goto into the middle of the loop body, a Duff's-device-style entry that avoids a separate tail loop. Afterwards, if the result is below sum, it is raised to sum, so every symbol costs at least one bit. The function serves as a prefix-code size estimate, not an arithmetic-coder bound, and a Huffman code never spends less than one bit per symbol. Callers such as the greedy block splitter compare these values to decide merges.

FastLog2(v) returns kBrotliLog2Table[v] for v < 256 and calls log2 (or log times 1/ln 2 on platforms without log2) otherwise. Two properties matter. The table answers the overwhelmingly common small counts with one load. And FastLog2(0) is defined to be 0, so zero counts contribute 0 * 0 with no branch in the loop and no -infinity. The comment states this property: 'with the property of log2(0) == 0'. Log2FloorNonZero is the integer counterpart and uses a bit-scan intrinsic (BROTLI_BSR32) when available, falling back to a shift loop.

Cost: one load or one libm call plus a multiply-add per bin. The table is 256 doubles, 2 KiB.

Reuse this in any place that scores histograms: compressors, decision-tree split criteria, feature selection, image predictor selection. The subtraction form also makes incremental updates easy. When one count changes from c to c+1, only two terms change.

Pitfalls. Relying on log2(0) = 0 is a convention. If you swap in a library log2, zero bins produce NaN (0 * -inf). Floating-point cancellation between T·log T and Σ c·log c is acceptable for size estimates, but do not use the result to compare nearly identical tiny differences. The one-bit floor is right for prefix codes and wrong for arithmetic or ANS coders, so decide which coder you are modeling. And BrotliBitsEntropy is payload only. For decisions that create or destroy codes, add a header term, as BrotliPopulationCost does, or pass a threshold, as the block splitter does with split_threshold_.
```

### Sliding-window per-position literal cost estimate

`c/enc/literal_cost.c: BrotliEstimateBitCostsForLiterals, EstimateBitCostsForLiteralsUTF8`. Problem: a match finder needs the cost of emitting each byte as a literal before the entropy codes exist. Trick: an incrementally maintained histogram over a window centered on the byte gives −log2(count/total), split into UTF-8 position classes for text. Trap: zero counts, very cheap bytes and early positions need clamping and fudge terms.

```text
Optimal parsing compares 'emit these bytes as literals' with 'emit a copy'. That requires a per-position literal cost before the final Huffman codes are known. A global histogram ignores local changes in statistics. A per-position model from scratch would cost O(n·window). BrotliEstimateBitCostsForLiterals fills cost[i] for each position in one linear pass.

In the binary path, the histogram is first filled with the first min(2000, len) bytes. For each i it removes data[i - 2000] once i >= 2000 and adds data[i + 2000] while that position is in range, so the window is roughly centered on i and includes future bytes. The count of bytes in the window, in_window, is updated alongside. The cost is log2(in_window) - log2(max(count, 1)) + 0.029. Values under 1.0 are compressed toward one bit with 0.5*x + 0.5, which reflects that a prefix code rarely gets a literal below one bit.

If the input is mostly UTF-8 (BrotliIsMostlyUTF8), a second path keeps three histograms of 256 bins each. The histogram is chosen by the byte's position in a UTF-8 sequence, which UTF8Position derives from the previous two bytes: an ASCII byte, then the second byte after a lead byte, or the third byte of a 3-byte sequence. DecideMultiByteStatsLevel first counts these classes over the whole input and lowers the modeling depth when multi-byte sequences are rare. It returns 0 if fewer than 25 non-ASCII positions occur and otherwise 1; the source comment says 2 'should' be used but 1 compresses better. The window is smaller (495 each side) because the statistics are split three ways. Each insertion or removal computes the class of the byte being added or removed from its own predecessors, so each of the three histograms stays consistent with its in_window_utf8 count. The first 2000 positions get an extra cost of 0.35 plus a linearly growing term, an empirical correction described in the comment.

Cost: O(len) time, 256 or 768 counters, and one float per position.

Reuse this for any cost-based parser (LZ optimal parsing, tokenizers with byte fallbacks) that needs adaptive local literal costs, and more generally whenever you need a moving-window frequency estimate. Two array updates per step replace any recomputation.

Pitfalls: forgetting the max(count, 1) clamp yields log2(0). Off-by-one asymmetry between the add and remove indices makes the counts drift and eventually go negative (they are size_t here, so they wrap). In the class-split version, removing a byte under a different class than the one it was added under corrupts the histograms. The fudge constants were tuned for Brotli's codes; treat them as hints, not truths.
```

### Greedy histogram clustering with a best-first pair list

`c/enc/cluster_inc.h: BrotliHistogramCombine, BrotliCompareAndPushToQueue, BrotliClusterHistograms, BrotliHistogramRemap, BrotliHistogramReindex`. Problem: reduce up to thousands of context or block histograms to at most 256 shared codes. Trick: repeatedly merge the pair with the largest estimated bit saving, keep only the best pair at index 0, and work in batches of 64. Trap: pairs touching merged clusters must be purged, and inputs remapped afterward.

```text
Each (block type, context) histogram could get its own Huffman code, but every code costs header bits, and the format caps the count. Clustering merges histograms when the combined cost, including the context-map saving, is below the separate costs.

A pair's score is cost_diff = cost(A+B) - cost(A) - cost(B) + 0.5 * ClusterCostDiff(|A|, |B|), with costs from BrotliPopulationCost. ClusterCostDiff = a·log a + b·log b - (a+b)·log(a+b), which is negative and models the context map becoming cheaper to code once fewer distinct cluster IDs appear. Negative cost_diff means a saving.

The pair list is not a real heap. Its only invariant is that pairs[0] is the best pair. HistogramPairIsLess orders by cost_diff and breaks ties by the index distance idx2 - idx1. A new better pair goes to slot 0 and the old front moves to the end. BrotliCompareAndPushToQueue prunes early. If the list is non-empty, a pair is pushed only if cost_combo < max(0, best.cost_diff) - partial_diff, that is, only when it would actually save bits. A pair with an empty histogram is always accepted at no cost. When the list is empty, everything is accepted. That lets later forced merges proceed.

BrotliHistogramCombine loops while num_clusters > min_cluster_size. When the best pair stops saving bits (cost_diff >= threshold, which starts at 0), it raises the threshold to 1e99 and sets min_cluster_size = max_clusters: merging continues only to meet the cap. A merge adds B into A, stores the already computed cost_combo, sums the cluster sizes, rewrites symbols that pointed at B, removes B from the cluster list, filters out every pair touching A or B (re-establishing the best-at-front invariant while compacting), and pushes new pairs of A with all survivors.

BrotliClusterHistograms runs this in two phases. First, batches of 64 inputs with all pairs allowed. Then a global pass whose pair list is capped at min(64·n, n/2·n). BrotliHistogramRemap then reassigns each original histogram to the cluster that minimizes cost(in + cluster) - cost(cluster), starting from the previous input's choice so ties keep neighbors together. It rebuilds the cluster histograms from the new assignment. BrotliHistogramReindex renumbers the clusters in order of first appearance, which gives a canonical, cheaper context map.

Cost: O(n²) population-cost evaluations per batch. Each merge costs O(pairs + n) evaluations, which batching keeps manageable.

Reuse this for any agglomerative clustering where the merge benefit is expensive and non-metric, and where you need a hard cap plus 'merge while profitable'.

Pitfalls: stale pairs referencing merged indices; recomputing costs you already have (store cost_combo); skipping the remap, which leaves inputs stuck in early greedy choices; and pushing every pair, which turns memory quadratic.
```

### Viterbi-style block assignment with capped cost differences

`c/enc/block_splitter_inc.h: FindBlocks, SplitByteVector, RemapBlockIds, RefineEntropyCodes`. Problem: assign each symbol to one of N entropy codes so that coding cost plus a fixed switch penalty is near minimal. Trick: one forward pass keeps per-code costs relative to the best, capped at the switch cost, with a bitmap of capped positions; trace back from the end. Trap: never store full predecessor arrays.

```text
Block splitting labels each position with a block type. The full dynamic program has state 'current code' and transition cost 'switch penalty'. It would normally need O(length × N) predecessor pointers. FindBlocks reduces that to N bits per position.

First it precomputes insert_cost[symbol*N + k] = log2(total_k) - BitCost(count_k[symbol]), where BitCost(0) = -2. A symbol missing from histogram k therefore costs log2(total)+2 bits rather than infinity. The table is filled in reverse symbol order so row 0 can temporarily hold the log2(total) values: each entry of row 0 reads that value just before overwriting it.

The forward pass keeps cost[k], the extra cost of being in code k at this position compared with the best code. For each symbol it adds insert_cost to every cost[k] and records the argmin as block_id[pos]. It then subtracts the minimum from all entries. Any entry at or above the switch cost is clamped to the switch cost, and the bit for code k at this position is set in switch_signal. The clamp is exact. A path that is worse by at least the switch cost can always be replaced by switching from the best path at that point, so only the difference up to the cap matters, and a capped entry means 'arrive here by switching'.

Traceback starts with the argmin at the last position and walks backward. Wherever the current code's switch bit is set and the argmin at that position differs, it switches to that argmin and counts a block. Positions are relabeled along the way. For the first 2000 symbols the switch cost is scaled by 0.77 rising to about 0.84, which favors more blocks at the start.

SplitByteVector wraps it in a k-means-like loop. It seeds N histograms from evenly spaced strided samples with a random offset (MyRand is a multiplicative LCG, seed times 16807). RefineEntropyCodes adds random samples to them round-robin. Then, 3 or 10 times depending on quality: FindBlocks, RemapBlockIds (renumber to the IDs actually used, which shrinks N), and rebuild the histograms from the assignment. ClusterBlocks then merges the blocks into at most 256 types.

Cost: O(length × N) time with N ≤ 256, length × ceil(N/8) bytes for the bitmap, and alphabet × N doubles for the cost table.

Reuse this for segmenting any sequence among a fixed set of models with a constant switching penalty: change-point detection, choosing a predictor per row or tile, code-page detection.

Pitfalls: forgetting to subtract the minimum, so doubles drift without bound; clamping without recording the switch bit; tracing back forward; using an infinite cost for unseen symbols, which makes any histogram that missed a symbol unusable; and keeping unused codes between iterations instead of remapping them.
```

### Online greedy block splitting with merge-or-new decisions

`c/enc/metablock_inc.h: BlockSplitterFinishBlock, BlockSplitterAddSymbol; c/enc/metablock.c: BrotliBuildMetaBlockGreedyInternal`. Problem: split streams into blocks at fast quality levels without a multi-pass optimizer. Trick: collect a fixed number of symbols, then compare entropy of merging with the last or the second-last block type against a new-type threshold, and grow the target while merging. Trap: decisions are irreversible, and type and histogram limits must be enforced.

```text
The optimal splitter needs several passes and large temporary arrays. For lower qualities Brotli uses a one-pass splitter that consumes symbols as the commands are walked and makes local decisions. There is one splitter per category (literals, commands, distances), each with its own parameters. Literals use alphabet 256, minimum block 512 and threshold 400. Commands use 704, 1024 and 500. Distances use 64, 512 and 100.

BlockSplitterAddSymbol adds the symbol to the current histogram. When block_size_ reaches target_block_size_ it calls BlockSplitterFinishBlock. That function remembers the last two block types (last_histogram_ix_[0..1]) and their entropies. It computes the entropy of the current histogram and of the current merged with each of the two (combined_histo[j]), then diff[j] = combined - current - last[j]: the bit cost of merging rather than keeping the codes separate.

There are three outcomes. If both diffs exceed split_threshold_ and fewer than 256 types exist, it emits a new block with a new type: shift the last-two window, record the entropy, start a fresh histogram, and reset the target to min_block_size_. Otherwise, if diff[1] < diff[0] - 20, it emits a new block that reuses the second-last type. It swaps the two remembered types and replaces that type's histogram with the combined one. This captures the alternating A B A B pattern that block-switch codes encode cheaply. Otherwise it extends the last block: add the length, replace the histogram with the merged one, update the entropy. After the second consecutive merge it raises target_block_size_ by min_block_size_, so stable regions are checked less often and decisions see more data.

The entropy used is BrotliBitsEntropy without header cost. The split_threshold_ parameter stands in for the cost of a new code plus the block switch. Histograms are preallocated as min(blocks, 256 + 1). The +1 is the scratch slot for the current histogram when the type limit is reached, as the init comment explains. The literal variant has a context-aware sibling (ContextBlockSplitter) that holds one histogram per context.

Cost: one entropy computation per alphabet bin per decision, roughly O(alphabet) every min_block_size symbols. Memory is linear in the number of types.

Reuse this in streaming segmentation where you can afford only local lookahead: adaptive encoders, log or telemetry compressors, fast modes of any multi-model coder. Looking at two previous types rather than one is cheap and catches alternation.

Pitfalls: comparing raw entropy without a threshold makes every block merge. Forgetting to clear the current histogram after a merge double-counts symbols. The final call (is_final) must flush the partial block and set the histogram count to the number of types. Not capping the number of types overflows the 8-bit type field.
```


## libjxl: the rANS coder

### rANS decode step with 12-bit distribution precision

`lib/jxl/dec_ans.h: ANSSymbolReader::ReadSymbolANSWithoutRefill`. Decoding one symbol must invert the encoder exactly. The low 12 bits of a 32-bit state choose a slot, and state = freq*(state>>12)+offset rebuilds the previous state. The trap: offset is the slot's rank among the symbol's own slots, not the raw slot number.

```text
Problem: decode a symbol from a single integer state using a distribution whose frequencies sum to a power of two, here ANS_TAB_SIZE = 1<<ANS_LOG_TAB_SIZE = 4096. The state carries fractional bits between symbols, so the cost per symbol is close to -log2(freq/4096).

How the code does it. The state is a uint32_t, and after every step it is kept in [2^16, 2^32). Each step:
1. res = state & 4095 is the slot in [0, 4096).
2. A lookup (AliasTable::Lookup) maps the slot to (symbol, freq, offset). Here offset is the number of the symbol's own slots that come before this slot in a fixed order, so offset is in [0, freq).
3. state = freq * (state >> 12) + offset.
4. If the state is now below 2^16, shift it left by 16 and OR in the next 16 bits from the stream. This is done branchlessly: new_state is always computed, then selected, and Consume(normalize ? 16 : 0) is called.
The encoder does the inverse: it maps (state, symbol) to ((state / freq) << 12) + slot, where slot is the offset-th slot belonging to the symbol. The two steps cancel only if both sides agree on the order of a symbol's slots. That is why the encoder builds its reverse map by running the decoder's own Lookup over every slot (see the alias table entry).

Precision. ANS_LOG_TAB_SIZE is 12. A comment in ans_params.h says 14 gave about 0.2% at one quality setting (d1) and was worse at another (d8), so it was not worth the encoder complexity. With 12 bits a symbol's probability is at least 1/4096. The step needs only a multiply of the frequency by the 20-bit quotient state>>12, and no division. The 2^16 lower bound leaves exactly room for 16-bit renormalisation. The rule is: a 32-bit state, 16-bit IO, and a table of at most 2^16 entries.

Cost: one table load, one multiply, one shift, one add. Refill of the bit reader is separate (ReadSymbol calls br->Refill() first, the WithoutRefill variant leaves it to the caller), so a hot loop can refill once and decode several symbols.

Side benefit: the whole ANS decoder state is one uint32_t. ANSSymbolReader::Checkpoint stores state, num_to_copy, copy_pos and num_decoded, plus a copy of up to kMaxCheckpointInterval (512) LZ77 window entries. It does not store the bit position; the caller tracks that separately. Save/Restore copies the window only when LZ77 is in use, so it stays cheap.

Reuse it for any static-model entropy coder that needs near-arithmetic-coding efficiency with table-driven speed. For adaptive models, where frequencies change per symbol, the reverse-map tables are costly to rebuild and a binary or range coder fits better.

Mistakes when reimplementing it:
- Using the slot number itself as the offset instead of its rank among the symbol's slots.
- Letting the frequencies sum to something other than exactly 2^12. InitAliasTable enforces sum == range with JXL_ENSURE.
- Renormalising before the update instead of after it. In libjxl the decoder updates first and then refills, which mirrors the encoder's flush-then-update.
- Allowing a zero frequency for a symbol that actually occurs.
```

### Encoder renormalisation by predicting overflow before the update

`lib/jxl/enc_ans.h: ANSCoder::PutSymbol`. The encoder must keep its 32-bit state in range across encode steps. Before encoding, it emits the low 16 bits whenever (state >> 20) >= freq, which bounds the result below 2^32. The trap: the threshold depends on each symbol's frequency, and the flush must come before the update so it mirrors the decoder's refill.

```text
Problem: rANS encoding grows the state by about log2(4096/freq) bits per symbol. The state must stay in the interval the decoder expects, [2^16, 2^32), and it may only be emptied in whole 16-bit units.

How PutSymbol does it:
1. If (state >> (32 - 12)) >= freq, that is state >= freq << 20, it returns bits = state & 0xffff with nbits = 16 and sets state >>= 16.
2. It then computes state = ((state / freq) << 12) + reverse_map[state % freq] (through the reciprocal trick, see that entry).

Why the bounds hold. Assume the state starts in [2^16, 2^32).
- No flush: state < freq*2^20, so state/freq < 2^20 and the new state is below 2^32.
- Flush: the shifted state is below 2^16 but at least freq*2^4. So state/freq >= 16, and after the shift by 12 the new state is at least 2^16.
- No flush, lower bound: state >= 2^16 and freq <= 4096 give state/freq >= 16, so again the new state is at least 2^16.
One 16-bit flush is always enough, so the code uses a single if and no loop. On the decode side, after the update the decoder checks state < 2^16 and pulls in 16 bits. That is the exact time reverse of the flush. The decoder renormalises after decoding symbol i, and the encoder flushed before encoding symbol i, so the same 16 bits belong to the same token on both sides.

The flush threshold is per symbol (freq << 20) rather than a fixed constant. This is what lets one 16-bit emit suffice for every frequency, including freq = 4096. For that frequency state >> 20 is at most 4095, so the coder never flushes, which is correct: a certain symbol costs zero bits.

Cost: one shift and one compare per symbol, with no loop.

When to reuse: any rANS with byte or word IO. The general rule is that the flush threshold equals ((L >> scale_bits) << io_bits) * freq, where L is the lower bound of the state interval. Here L = 2^16, scale_bits = 12 and io_bits = 16, which gives freq << 20.

Mistakes when reimplementing it:
- Using a fixed threshold such as state >= 2^31, which breaks for small or large frequencies.
- Flushing after the update instead of before it.
- Emitting the high bits instead of the low 16 bits.
- Forgetting that the decoder ORs the 16 bits it reads into the low end of (state << 16), so the emitted value must be exactly state & 0xffff.
```

### Encode tokens backwards, buffer bits reversed, emit forwards

`lib/jxl/enc_ans.cc: WriteTokens (addbits lambda and output loop)`. rANS is last-in-first-out, but the decoder must read the stream forwards. The encoder walks the tokens from last to first and packs every new bit group below the earlier ones. It then writes the final state, the newest chunk, and the older chunks in reverse. The trap is getting the order wrong within and across chunks.

```text
Problem: an rANS decoder takes symbols out in the reverse of the order the encoder put them in. To decode tokens 0..n-1 in order, the encoder must process tokens n-1..0. The bits it produces during that pass must still come out in an order that a forward-reading decoder consumes correctly.

How WriteTokens does it, for the ANS path:
1. Loop i from end-1 down to 0. For each token, compute the hybrid-uint token and its extra bits, then call addbits(extra_bits, nbits) and after that addbits(ans_bits, ans_nbits) from PutSymbol.
2. addbits keeps a 64-bit accumulator allbits with numallbits valid bits. It does allbits <<= nbits; allbits |= bits. The group added most recently therefore ends up in the lowest bits. The BitWriter writes values LSB-first, so the lowest bits come out first.
3. If adding a group would exceed BitWriter::kMaxBitsPerCall, the accumulator is pushed to the vectors out and out_nbits and reset.
4. After the loop: writer->Write(32, ans.GetState()), then writer->Write(numallbits, allbits) for the newest, partial chunk, then out[] from the last element down to the first.
Result: the decoder first reads the 32-bit state (ANSSymbolReader's constructor reads ReadFixedBits<32>), then the bits belonging to token 0, then token 1, and so on. Within one token, the ANS renormalisation bits are added after the extra bits, so they sit lower and come first. This matches the decoder, which renormalises inside ReadSymbol before ReadHybridUintConfig reads the extra bits.

Invariant: each chunk is a reversed stack whose top is at the low end, and the list of chunks is a stack as well, so it is emitted last-pushed first. Two levels of reversal together turn the encoder's backward pass into forward output.

Cost: one pass over the tokens, plus about one 64-bit word per kMaxBitsPerCall bits of temporary memory. There is no separate bit-reversal pass. The whole token stream for a section must be in memory before writing, which ANS requires anyway.

When to reuse: any LIFO coder (rANS, tANS, stack-based codes) feeding an LSB-first forward bit reader, especially when raw bits are mixed with coded bits. With an MSB-first writer you would append the high-order end instead, and the reasoning changes.

Mistakes when reimplementing it:
- Writing out[] forwards.
- Writing the final state at the end instead of at the start.
- Adding the ANS bits before the extra bits, which swaps their order in the stream.
- Shifting a 64-bit accumulator past its width. The overflow check against kMaxBitsPerCall prevents that.
```

### Initial ANS state as a built-in integrity check

`lib/jxl/ans_params.h: ANS_SIGNATURE; lib/jxl/dec_ans.h: CheckANSFinalState`. A decoder wants to detect a corrupt or truncated stream at no extra cost. The encoder starts from a known state, 0x13<<16, and a correct decode always ends in that same state. The trap is checking before every symbol has been read, or forgetting that fuzzing builds turn the check off.

```text
Problem: entropy-coded data usually has no checksum, and a corrupt stream can decode into plausible garbage. rANS gives a free check, because decoding is the exact inverse of encoding. After the last symbol is decoded, the decoder's state equals the state the encoder started from.

How libjxl does it. ANSCoder's constructor sets state_ = ANS_SIGNATURE << 16, which is 0x130000. The comment on the constant reads 'Initial state, used as CRC'. The value lies inside the legal interval [2^16, 2^32), so the first PutSymbol needs no special case. The encoder writes its final state as the first 32 bits. The decoder loads it in the ANSSymbolReader constructor, runs the inverse steps, and CheckANSFinalState() returns state_ == (ANS_SIGNATURE << 16u). Callers such as coeff_order.cc fail decoding when it returns false. In prefix-code mode the reader initialises state_ to the same value and never changes it, so the same check passes trivially and callers need no mode-specific logic.

What it catches. Bit errors in the renormalisation words or the stored state change the state path. Any wrong count of symbols read, too many or too few, leaves the state somewhere other than the signature. The check is not cryptographic: a corruption could by chance end on 0x130000, and errors confined to raw extra bits do not touch the ANS state at all.

Cost: zero extra bits in the stream (the 32-bit state has to be stored anyway) and one compare at the end.

The fuzzing hook: under FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION the check always returns true. Fuzzers can then explore code after the decode loop instead of being rejected at the end of every mutated stream.

When to reuse: any rANS or tANS stream with a static model. Pick a starting constant that is a valid normalised state. Using the lower bound itself also works, but a distinctive value is easier to spot in a debugger.

Mistakes when reimplementing it:
- Choosing an initial state outside the renormalisation interval, such as 0 or 1. That breaks the first PutSymbol's bounds.
- Checking the state after only part of the symbols have been read.
- Forgetting that skipping logic must still leave the state exactly as real decoding would. In libjxl, IsSingleValueAndAdvance is only allowed for frequency-4096 symbols, whose decode step leaves the state unchanged.
```

### Interleaving raw extra bits with the ANS stream

`lib/jxl/dec_ans.h: HybridUintConfig::Encode and ANSSymbolReader::ReadHybridUintConfig; lib/jxl/enc_ans.cc: WriteTokens`. Large integers need wide alphabets, which fit ANS badly. Each value is split into a small token, coded with ANS, plus nbits raw bits stored right next to it in the same bit stream. The trap: the decoder must read the raw bits only after the symbol's renormalisation, so the encoder must add them in the mirrored order.

```text
Problem: ANS here supports at most 256 symbols (ANS_MAX_ALPHABET_SIZE). Residuals and lengths can be up to 2^32. The high-entropy low bits of large values are close to uniform, so entropy coding them wastes table space and gains nothing.

How the split works (HybridUintConfig with split_exponent, msb_in_token and lsb_in_token):
- Values below split_token = 1 << split_exponent are their own token, with no extra bits.
- For larger values, n = floor(log2(value)). The token encodes n - split_exponent, the msb_in_token bits just below the leading 1, and the lsb_in_token lowest bits. The remaining n - msb - lsb middle bits are raw bits.
- The decoder rebuilds the value as ((1<<msb | token_msb) << nbits | raw) << lsb | token_lsb, where nbits comes from the token.
Keeping the low bits in the token lets a sign or parity bit, which may be skewed, be entropy coded. The encoder tries several configurations per histogram (ChooseUintConfigs) and keeps the cheapest.

How the bits are interleaved. No second stream is used. In WriteTokens, while running backwards, the encoder calls addbits(bits, nbits) for the raw bits and then addbits for the ANS flush bits of PutSymbol. Because the buffer is reversed, the decoder sees the ANS renormalisation word first and then the raw bits. ReadHybridUintClusteredInlined does: br->Refill(), then ReadSymbolWithoutRefill, which may consume 16 bits, then ReadHybridUintConfig, which uses PeekBits(nbits) and Consume(nbits). A single refill covers both, since the comment says it 'covers ReadSymbolWithoutRefill + PeekBits'. The prefix-code path goes further and merges the code word and the extra bits into one Write call: data = code_bits | (extra << depth).

Cost: one bit stream and one read pointer. The number of raw bits per token must fit what a single refill guarantees. The decoder masks nbits &= 31 for speed instead of failing, and the bit reader is checked for health later.

When to reuse: any entropy coder for wide integers (DEFLATE length/distance codes, the Exp-Golomb style used in video). Interleaving is simpler than separate streams when the coder already shares a bit reader. Separate streams suit SIMD or parallel decoding better.

Mistakes when reimplementing it:
- Writing the raw bits on the wrong side of the ANS bits in the reversed encoder.
- Refilling between symbol and bits in a way that breaks the bit order.
- Not validating that split_exponent >= msb + lsb (DecodeUintConfig checks this).
- Shifting by 32 or more when nbits comes from a corrupt token.
```

### Division-free rANS encoding via precomputed reciprocal

`lib/jxl/enc_ans.h: ANSCoder::PutSymbol with RECIPROCAL_PRECISION; lib/jxl/enc_ans.cc: ANSBuildInfoTable (ifreq_)`. rANS encoding needs state/freq and state%freq for every symbol, and integer division is slow. Each symbol stores ifreq = ceil(2^44/freq), and the quotient becomes (state*ifreq)>>44. The trap: the shift must be at least state bits plus frequency bits, and the remainder must be derived from the quotient.

```text
Problem: the encoder's update needs q = state / freq and r = state % freq. Hardware division costs tens of cycles. freq is fixed per symbol for a whole stream, so a reciprocal can be computed once.

How the code does it:
- In ANSBuildInfoTable, for each symbol with freq != 0: ifreq_ = ((1ull << RECIPROCAL_PRECISION) + freq - 1) / freq. This is the ceiling of 2^44 / freq. RECIPROCAL_PRECISION is defined as 32 + ANS_LOG_TAB_SIZE, and the comment states that the precision must equal bits(state) + bits(freq). Symbols with freq 0 get ifreq_ = 1 as a placeholder.
- In PutSymbol, after renormalisation: v = (state_ * t.ifreq_) >> RECIPROCAL_PRECISION. state_ is uint32_t and ifreq_ is uint64_t, so the product is computed in 64 bits. Then offset = reverse_map[state_ - v*freq] and state_ = (v << 12) + offset.

Why it is exact. With ifreq = 2^44/f + e and 0 <= e < 1, the scaled product is x/f + x*e/2^44. The error is below x/2^44 < 2^-12 <= 1/f, because x < 2^32 and f <= 4096. The fractional part of x/f is at most (f-1)/f, so adding an error smaller than 1/f never crosses the next integer, and the floor equals floor(x/f) exactly. Rounding up is what keeps the error non-negative; truncating would make v one too small for exact multiples of f.

The 64-bit product does not overflow. After renormalisation x < f*2^20. With ifreq <= (2^44 + f - 1)/f, the product is at most 2^64 plus (f-1)*2^20 minus about 2^44/f, and f*(f-1) < 2^24 for f <= 4096. So the product stays below 2^64, and for f = 4096 it is x * 2^32 < 2^64. This depends on renormalising before the multiply.

Cost: 8 bytes per symbol of table and one 64-bit multiply plus shift per symbol. The remainder is one multiply-subtract. A #else branch keeps the plain / and % version as a reference.

When to reuse: any loop that divides by one of a small set of fixed divisors (rANS encoders, fixed-point scaling, bucketing). Size the precision from the maximum numerator and the maximum divisor. When the numerator range is larger, use the Granlund-Montgomery or libdivide forms, which add a correction term.

Mistakes when reimplementing it:
- Using floor(2^k/f) instead of the ceiling.
- Choosing k smaller than bits(x) + bits(f).
- Multiplying in 32 bits.
- Computing the remainder with a separate % operation, which brings the division back.
```

### Alias table mapping slots to symbols, with encoder reverse map

`lib/jxl/ans_common.cc: InitAliasTable; lib/jxl/ans_common.h: AliasTable::Lookup; lib/jxl/enc_ans.cc: ANSBuildInfoTable`. A 4096-slot decode table per context would use too much cache. A Walker-style alias table splits the slots into one bucket per symbol, each holding at most two symbols. The encoder builds its offset-to-slot map by running the decoder's Lookup itself. The trap is defining the offset order on the two sides independently.

```text
Problem: rANS decoding needs slot -> (symbol, freq, offset within the symbol). A flat table of 4096 entries per context is too large, since the comments mention about 64 tables. The encoder in turn needs the inverse, (symbol, offset) -> slot.

How the table is built (InitAliasTable):
1. Trailing zero frequencies are removed. If nothing is left, a single symbol with the full range is substituted, so a crafted empty histogram still yields a valid table.
2. With table_size = 1 << log_alpha_size buckets, entry_size = 4096 / table_size. Bucket i starts out holding symbol i with cutoffs[i] = freq[i] slots.
3. Buckets are put into an overfull stack (cutoff > entry_size) or an underfull stack (cutoff < entry_size). Absent symbols count as underfull with cutoff 0.
4. While some bucket is overfull, pop one overfull bucket o and one underfull bucket u. Bucket u is topped up with the last entry_size - cutoffs[u] slots of symbol o: right_value = o, offsets1 = cutoffs[o] after reduction. Bucket o is pushed back according to its new size. Each pass fills one bucket exactly, so the loop ends, and each bucket ends up with at most two symbols.
5. Finally offsets1 -= cutoff for each bucket, so that Lookup can return offsets1 + pos for the right-hand part. freq0 and freq1 ^ freq0 are stored as well.

Lookup: i = value >> log_entry_size and pos = value & (entry_size - 1). If pos < cutoff, the result is symbol i with offset pos (offsets0 is always 0). Otherwise it is right_value with offset offsets1 + pos. The order of a symbol's slots is: its own bucket first, then slices borrowed into other buckets in the order the algorithm created them. Nobody writes this order down explicitly.

The encoder therefore does not try to recompute it. ANSBuildInfoTable runs Lookup for every i in [0, 4096) and stores reverse_map_[s.offset] = i. The encoder and decoder agree because they share one function. The cost is one pass of 4096 lookups per histogram and freq uint16 entries per symbol.

Cost: 8 bytes per bucket, so 256 buckets take 2 KiB, against 16 KiB or more for a flat table. Building takes O(alphabet) time.

When to reuse: rANS or tANS decoders with many contexts, sampling from discrete distributions (classic Walker/Vose), or any 'value -> bucket with two outcomes' mapping. The number of buckets must be at least the alphabet size and must divide the range.

Mistakes when reimplementing it:
- Deriving the encoder's slot order by hand.
- Letting offsets1 underflow. The comment notes it cannot, because the value was initialised from the overfull bucket's remaining count.
- Breaking the implicit rule, stated in a header TODO, that offsets after the cutoff are at least the cutoff.
```

### Packed alias entry for a branchless, CMOV-friendly lookup

`lib/jxl/ans_common.h: AliasTable::Entry and AliasTable::Lookup`. The decoder's per-symbol table lookup must not branch on data, because mispredictions dominate. Each alias entry is packed into eight bytes and read with one 64-bit load. A conditional select zeroes the high half, and freq is recovered as freq0 ^ (freq1^freq0 or 0). The trap is a compiler reordering that turns the select back into a branch.

```text
Problem: whether a slot falls in a bucket's left part (symbol i) or right part (right_value) is essentially random, so an if/else costs a branch misprediction about half the time on every decoded symbol.

The layout is #pragma pack(1) and exactly 8 bytes: cutoff (u8), right_value (u8), freq0 (u16), offsets1 (u16), freq1_xor_freq0 (u16). A static_assert checks that sizeof(Entry) equals sizeof(uint64_t).

Lookup on little-endian hosts:
1. memcpy the entry into a uint64_t. memcpy avoids aliasing problems and compiles to one load.
2. cutoff = entry & 0xFF, right_value = (entry >> 8) & 0xFF, freq0 = (entry >> 16) & 0xFFFF.
3. greater = pos >= cutoff.
4. conditional = greater ? entry : 0, a single CMOV. From it, offsets1_or_0 = (conditional >> 32) & 0xFFFF and freq1_xor_freq0_or_0 = conditional >> 48.
5. value = greater ? right_value : i; offset = offsets1_or_0 + pos; freq = freq0 ^ freq1_xor_freq0_or_0.
The XOR trick works because x ^ 0 = x and freq0 ^ (freq1 ^ freq0) = freq1, so one conditional mask selects both fields. The left-part offset is pos itself, since offsets0 is always 0, so no extra select is needed. The comments record the alternatives that were measured: BEXTR (2 cycles on Haswell), SET plus shift (register spills), and a plain ternary (long dependency chain). They also warn: 'moving this code may interfere with CMOV heuristics'. Big-endian builds fall back to separate field loads with ternaries.

The decoder also prefetches. After updating the state it calls AliasTable::Prefetch(table, state & 4095, ...), so the bucket for the next symbol, assuming the same context, is on its way to cache.

The same ideas show up in renormalisation. new_state = (state << 16) | PeekFixedBits<16>() is always computed, then state = normalize ? new_state : state and Consume(normalize ? 16 : 0). An #if keeps the branchy version for comparison, and the comment says the branchless form is 'about equally fast on SKX'.

Cost: entries are limited to 8-bit symbols and cutoffs and 16-bit frequencies and offsets, which fits a 12-bit table with at most 256 symbols. The code depends on byte order.

When to reuse: any hot table lookup with a two-way data-dependent choice. Store field B as B ^ A so that one masked load selects between A and B. Pack the record into a power-of-two width for single loads.

Mistakes when reimplementing it:
- Reading fields through a type-punned pointer instead of memcpy.
- Forgetting the endian fallback.
- Widening a field so the entry no longer fits 8 bytes.
- Assuming the compiler emits CMOV without checking the generated assembly.
```

### Full-probability symbol that leaves the state unchanged

`lib/jxl/ans_common.cc: InitAliasTable (single_symbol case); lib/jxl/dec_ans.h: IsSingleValueAndAdvance`. A context that only ever produces one symbol should cost nothing and decode in O(1) per run. Its frequency is set to 4096, and the alias table is built so each slot's offset equals the slot itself, making the update an identity. The trap is the generic table, whose offsets break this.

```text
Problem: many contexts are degenerate, for example always zero. In principle such a symbol costs 0 bits, and a decoder could output a whole run without touching the stream. With a general alias table, a symbol of frequency 4096 still maps the slot through offsets that may not equal the slot, so the state changes on every decode. Skipping decodes would then desynchronise the coder.

How the code does it. InitAliasTable checks for a symbol with v == ANS_TAB_SIZE and asserts that there is only one. It then fills every bucket i with cutoff = 0 (everything is in the right part), right_value = sym, offsets1 = entry_size * i, freq0 = 0 and freq1_xor_freq0 = 4096. Lookup of slot value then gives offset = entry_size*i + pos = value and freq = 4096. The decode update becomes 4096*(state>>12) + (state & 4095) = state, the identity. Since the state does not change, no renormalisation happens and no bits are consumed. The comment explains the special case: because offsets0 is hard-coded to 0, the general construction cannot produce this result.

Encoder side: PutSymbol with freq = 4096 never flushes, because state >> 20 is at most 4095. It computes (state/4096 << 12) + reverse_map[state % 4096]. Since ANSBuildInfoTable built reverse_map from the same identity Lookup, this is state again. Both sides agree on zero cost.

The decoder uses this in IsSingleValueAndAdvance(ctx, &value, count). In ANS mode, with no LZ77 copy pending, it looks up the current slot. If the result has freq == ANS_TAB_SIZE, is below split_token (no extra bits), and is below the LZ77 threshold, it returns the value without changing the state. It also pushes the value count times into the LZ77 window, so later copies stay correct. The caller can then fill a whole region with one call. CheckANSFinalState still holds afterwards, because real decoding would not have changed the state either.

The decoder also records degenerate_symbols per histogram when only the last nonzero symbol has weight, and the empty-histogram case becomes the same single-symbol table (symbol 0).

Cost: one branch at table build time.

When to reuse: any rANS or tANS implementation that wants fast paths for constant contexts. Check that the update for a full-probability symbol is exactly the identity, and only then allow skipping.

Mistakes when reimplementing it:
- Skipping decodes when the state would actually change.
- Forgetting the side effects of skipping, such as LZ77 history.
- Skipping symbols that have raw extra bits.
```

### Compact histogram coding with an implied balancing bin

`lib/jxl/dec_ans.cc: ReadHistogram; lib/jxl/ans_common.h: GetPopulationCountPrecision; lib/jxl/enc_ans.cc: ANSEncodingHistogram::Encode and RebalanceHistogram`. The decoder needs the exact normalised frequencies, summing to 4096, without paying 12 bits per symbol. Log2 classes are sent first, then a few mantissa bits set by a shift. The largest bin is left out and derived as 4096 minus the rest. The trap: the encoder must choose counts that are representable and still sum exactly.

```text
Problem: sending normalised counts costs header bits, and the counts must sum exactly to ANS_TAB_SIZE or the alias table is invalid. Most of a count's entropy is in its magnitude. Low-order bits of large counts barely change the compressed size.

The format (Encode / ReadHistogram):
- A 1-bit 'simple' flag. Simple codes hold 1 or 2 symbols, each a VarLenUint8. One symbol gets 4096, two symbols send the first count in 12 bits and the second gets 4096 minus it.
- Otherwise a 'flat' flag: only the alphabet size is sent, and CreateFlatHistogram spreads 4096 as evenly as possible, giving the larger counts to the first symbols.
- Otherwise: a shift value (an Elias-gamma-like code), the alphabet size minus 3, and per symbol bit_width = floor(log2 count) + 1, coded with a fixed 7-bit-lookup Huffman table. A special width value (logcount == ANS_LOG_TAB_SIZE) means run-length 'repeat the previous count' of at least 5. After that, for each count, GetPopulationCountPrecision(logcount, shift) = min(logcount, shift - ((12 - logcount) >> 1)), clamped at 0, mantissa bits follow. Large counts get more bits, small counts fewer, and the shift sets the overall accuracy.
- The bin with the largest bit width, the first such bin, is the omitted bin. Its count is never sent: counts[omit_pos] = 4096 - sum(others). The decoder fails if that is <= 0, and also if the omitted bin is directly followed by an RLE marker.

Encoder side: RebalanceHistogram scales the counts to 4096 and rounds each down to the nearest value representable at that shift (SmallestIncrementLog). The bin with the largest frequency becomes the balancing bin. A greedy loop then grows or shrinks other bins along a precomputed ladder of allowed values (allowed_counts), each time picking the step with the best entropy gain per unit. Fixed-point log2 tables (lg2) keep this in integers, and the 'tractor' penalties push the balance into (1, 4096). If the balancing bin cannot reach the largest width, it is swapped with the first bin of count >= 2048. ComputeBest tries several shifts (all 12, every other one, or 3, depending on strategy) and keeps the lowest header-plus-data cost, measured with a SizeWriter dry run of the same Encode.

Cost: typically a few bits per symbol of header. The encoder search is O(alphabet x steps x shifts).

When to reuse: any static entropy coder whose tables are sent in-band (ANS, arithmetic coding, Huffman lengths). The omitted-largest-bin idea alone removes both the sum constraint check and the most expensive count.

Mistakes when reimplementing it:
- Letting the balancing bin become zero or negative.
- Omitting a bin whose width is not the first maximum, which makes it ambiguous for the decoder.
- Including the omitted bin inside an RLE run (Encode deliberately breaks runs at omit_pos and omit_pos + 1).
- Writing mantissa bits that drop nonzero low bits; a debug check asserts that the dropped bits are zero.
```


## libjxl: alias tables for ANS decoding

### Alias table built by pairing overfull and underfull buckets

`lib/jxl/ans_common.cc: InitAliasTable`. To map 4096 ANS slots to symbols in O(1) without a 4096-entry table, split the range into equal buckets of two symbols each. Overfull buckets give slots to underfull ones using two stacks. The trap: the donated offsets must come from the top of the donor's remaining range.

```text
Problem: an ANS decoder needs to turn a slot in [0, range) into the symbol that owns it, plus the slot's rank among that symbol's slots. A direct table has one entry per slot. A cumulative-frequency table needs a search. With the alias method, each slot is resolved with one indexed load into a table that has one small entry per possible symbol.

How InitAliasTable does it. range = 1 << log_range (4096) and table_size = 1 << log_alpha_size. Each bucket covers entry_size = range >> log_alpha_size slots, and this division is exact because both are powers of two. Every symbol i starts as the owner of bucket i, with cutoffs[i] = distribution[i], meaning it claims cutoffs[i] slots. Symbols past the end of the distribution are padded with 0. Each index then goes into one of two vectors, overfull_posn (count > entry_size) or underfull_posn (count < entry_size). Exactly full buckets go in neither.

The loop pops one overfull index o and one underfull index u. It computes underfull_by = entry_size - cutoffs[u] and subtracts it from cutoffs[o]. It records a[u].right_value = o and a[u].offsets1 = the new cutoffs[o]. The donated slots are the top underfull_by occurrences of o, so their ranks start at the donor's reduced count. After that, o is reclassified as underfull, overfull or exactly full and pushed back if needed. Bucket u is now final: its first cutoffs[u] slots belong to u and the rest belong to o. Because the counts sum to range, total excess equals total deficit. So whenever the overfull stack is non-empty, the underfull stack is non-empty too. The code still checks this with JXL_ENSURE so a corrupt histogram cannot pop an empty vector.

A final pass handles two cases. Buckets that ended exactly full get right_value = i, offsets1 = 0 and cutoff = 0, which sends every position to the right-hand branch with offset = pos. Every other bucket gets cutoff = cutoffs[i], and offsets1 is pre-biased by subtracting the cutoff (see the offset-bias entry).

Guarantees: every symbol owns exactly distribution[s] slots. Each bucket holds at most two symbols. Each symbol's slots have the distinct ranks 0..freq-1. The work is O(table_size) after initialisation.

Cost: table_size entries of 8 bytes, at most 2 KiB for 256 symbols. A flat slot table would have 4096 entries.

Reuse it for any sampling or decoding table where a uniform index must map to a weighted category in constant time, such as random sampling or rANS/tANS decoding. It is not worth it when the alphabet is tiny and a linear scan of cumulative counts is cheaper.

Mistakes to avoid. Taking the donated slots from the bottom of the donor's range breaks the rule that own-bucket ranks are 0..cutoff-1. Using float probabilities, as in textbook Vose, instead of exact integer counts gives tables that are not bit-exact between encoder and decoder. Forgetting that the result depends on stack order: the offset order is defined by this algorithm, so encoder and decoder must run the identical procedure.
```

### Eight-byte packed alias entry read with one load

`lib/jxl/ans_common.h: AliasTable::Entry and AliasTable::Lookup`. Hot-path table entries are packed into exactly 8 bytes: cutoff, right symbol, freq0, biased offset and freq XOR. On little-endian targets they are read with one memcpy into a uint64_t and pulled out with shifts and masks. The trap: padding, endianness, or field widths that silently overflow.

```text
Problem: the decoder reads one alias entry for every decoded symbol, and there are about 64 tables of up to 256 entries live at once. Loading each field separately costs several memory operations with complex addressing. Wide fields also inflate the working set beyond L1.

Layout. Inside #pragma pack(push, 1) the Entry struct holds: uint8_t cutoff, uint8_t right_value, uint16_t freq0, uint16_t offsets1 and uint16_t freq1_xor_freq0, 8 bytes in total. The widths come from the format's limits. cutoff is less than entry_size, which is at most 128 because the decoder reads log_alpha_size as 5..8 against a 12-bit table. right_value is below 256 (ANS_MAX_ALPHABET_SIZE). Frequencies and offsets are at most 4096, so they fit in 16 bits.

Lookup. On little-endian builds the code does memcpy(&entry, &table[i], 8) into a uint64_t. A static_assert checks that sizeof(Entry) equals 8. Fields are then extracted as entry & 0xFF, (entry >> 8) & 0xFF and (entry >> 16) & 0xFFFF. The upper 32 bits hold offsets1 and freq1_xor_freq0, which are only needed on one branch. Using memcpy instead of a pointer cast avoids aliasing and alignment undefined behaviour, and compilers lower it to a single load. Big-endian builds fall back to ordinary member access, and a comment notes this generates several loads.

The builder in ans_common.cc narrows explicitly, for example static_cast<uint16_t>(freq0). The single-symbol special case stores ANS_TAB_SIZE = 4096 in a uint16_t field, which fits.

Cost: 8 bytes per bucket. The lookup is one load and a few ALU operations. The packing depends on the format's bounds. A larger table size, for example 2^16, or an alphabet above 256 would need wider fields and a 16-byte entry.

Reuse it whenever a small per-lookup record sits on a hot path. Choose field widths from proven bounds, pack to a power-of-two size, and read it as one machine word. Keep a portable fallback for the other byte order.

Mistakes to avoid. Leaving out the pack pragma, so the compiler pads the struct and the 64-bit shifts read the wrong bytes. Casting the pointer to uint64_t* instead of using memcpy. Assuming little-endian without a guard. Widening a field later and forgetting the static_assert that ties the struct size to the word size.
```

### Branch-free two-way select by masking the whole word

`lib/jxl/ans_common.h: AliasTable::Lookup`. Choosing between a bucket's own symbol and its alias without a hard-to-predict branch: zero the entire 64-bit entry with one conditional move, extract the alias fields, and recover freq as freq0 XOR (freq1 XOR freq0). The trap: reordering the code can stop the compiler emitting CMOV.

```text
Problem: whether a slot falls below or above the bucket's cutoff is essentially random. A branch on it mispredicts about half the time in an entropy decoder, which is expensive in the innermost loop.

How Lookup does it:
1. pos = value & entry_size_minus_1 and greater = pos >= cutoff.
2. conditional = greater ? entry : 0. This is a single select on the whole 64-bit word, and the code marks it as CMOV.
3. offsets1_or_0 = (conditional >> 32) & 0xFFFF and freq1_xor_freq0_or_0 = conditional >> 48. Both are automatically zero on the left-hand side.
4. The symbol is greater ? right_value : i, which is another select.
5. The offset is offsets1_or_0 + pos. The left-hand offset is implicitly 0 (see the offset-bias entry), so no second select is needed.
6. freq = freq0 ^ freq1_xor_freq0_or_0. On the left this is freq0 ^ 0 = freq0. On the right it is freq0 ^ (freq1 ^ freq0) = freq1.

The idea is to turn the per-field choice between two values into a choice between a value and zero. A difference-like encoding, here XOR, makes zero the neutral element. The source comments list the alternatives the authors rejected. BEXTR takes 2 cycles on Haswell. SET plus a shift caused register spills. A plain ternary on freq has a long dependency chain. XOR was also chosen over subtraction because it avoids implementation-defined unsigned-to-signed conversion. A comment warns that moving the code may defeat the compiler's CMOV heuristics.

Cost: one select instead of three, a few shifts, and one extra 16-bit field in the entry, which the 8-byte layout already has room for.

Reuse it anywhere a data-dependent two-way choice picks several fields together: alias sampling, two-level decode tables, branchless binary search steps. Store the second variant as base plus delta, or base XOR delta, and select the delta against zero once.

Mistakes to avoid. Selecting each field with its own ternary, which compilers may turn back into branches. Storing freq1 directly, which forces a second select. Storing a signed difference and paying for conversions. Not checking the generated assembly after refactoring, since the comment says CMOV generation here is fragile. Applying the trick where the condition is well predicted: a branch can then be just as fast.
```

### Bias the alias offset so both halves share one formula

`lib/jxl/ans_common.cc: InitAliasTable (final loop) and lib/jxl/ans_common.h: AliasTable::Entry`. Each slot also needs its rank among its symbol's slots. Rank equals stored offset plus position for both halves of the bucket, because the left base is fixed at 0 and the right base is pre-reduced by cutoff. The trap: the subtraction must never go negative in a 16-bit field.

```text
Problem: ANS decoding needs both the symbol and its offset, meaning the rank of this slot among all slots of that symbol. A bucket holds two runs: positions [0, cutoff) belong to the bucket's own symbol and [cutoff, entry_size) belong to the alias symbol. Storing a base for each run and computing base + (pos - start) costs a field and a subtraction on the hot path.

The convention:
1. Bucket i's own symbol occupies ranks 0..cutoff-1 of symbol i, in the bucket's own slots. offsets0 is therefore always zero, so it is not stored. The comment in Entry says so: "offsets0 is always zero".
2. For the alias run, the builder first stores the donor's reduced count r (the rank where the donated slots start) in offsets1. The final loop then does offsets1 -= cutoffs[i]. At lookup time, offset = offsets1 + pos = r + (pos - cutoff), the correct rank, with no subtraction at runtime.
3. For exactly full buckets, offsets1 = 0 and cutoff = 0, so offset = pos.

Why it cannot underflow. When underfull bucket u takes underfull_by = entry_size - cu slots from overfull o, the stored value is old_o - (entry_size - cu). That is at least cu exactly when old_o >= entry_size, which holds because o was overfull. So offsets1 - cutoff >= 0 and fits in uint16_t. The code comments state this, and the header's TODO warns that the order of offsets is defined by the build algorithm and must keep symbols after the cutoff at offsets at least as large as the cutoff.

This also explains why a symbol's own bucket must carry ranks 0..cutoff-1. Each donation takes ranks from the top of the donor's current count, so the slots left in the donor's own bucket are always the lowest ranks.

Cost: none at runtime. It removes a field and an operation. The invariant ties the builder and the lookup together, so neither can change alone.

Reuse it in any range-to-rank table with segmented runs. Fold the start of each segment into its stored base, so the lookup is base + raw position. Pin one segment's base to zero so it needs no storage.

Mistakes to avoid. Doing the subtraction at lookup time. Changing the donation order, for example taking slots from the bottom of the donor's range, which makes the left base non-zero. Storing the biased value in a signed type and hiding a real bug. Forgetting that the encoder must invert exactly this order: see the reverse-map entry.
```

### Power-of-two bucket size turns division into shift and mask

`lib/jxl/dec_ans.cc: ANSSymbolReader constructor (log_entry_size_, entry_size_minus_1_); lib/jxl/ans_common.cc: InitAliasTable`. The alias-table width is a power of two, 2^log_alpha_size, that divides the 4096-slot range. Bucket index and position are then value >> log_entry_size and value & (entry_size - 1). The trap: the alphabet must fit the table, and every context must share one table width.

```text
Problem: alias lookup needs value / entry_size and value % entry_size. Integer division is slow, and the alphabet size varies between contexts.

How the code does it. The table width is not the alphabet size. It is 1 << log_alpha_size, the next power of two that covers the largest symbol. The decoder reads log_alpha_size as ReadFixedBits<2>() + 5, so it is 5 to 8. The encoder picks 7, or 8 when LZ77 or streaming is on, or a computed log_size of at most 8. InitAliasTable computes entry_size = range >> log_alpha_size and notes that it is exact. It rejects distributions with more symbols than table_size, and padded symbols become underfull buckets with zero count. The ANSSymbolReader constructor precomputes log_entry_size_ = ANS_LOG_TAB_SIZE - log_alpha_size and entry_size_minus_1_ = (1 << log_entry_size_) - 1 once. Lookup then needs only a shift and an AND.

All histograms in one ANSCode share log_alpha_size. DecodeANSCodes allocates a single aligned block of num_histograms * (1 << log_alpha_size) entries. ReadSymbolANSWithoutRefill finds a context's table at alias_tables_ + (histo_idx << log_alpha_size_), which is another shift instead of a multiply or a pointer table.

The trade-off. A smaller table (log_alpha_size 5 gives 32 entries, 256 bytes) has a larger entry_size (128) and a smaller working set, but it limits the alphabet to 32 symbols. A wider table supports up to 256 symbols at 2 KiB per context. A cumulative table with search would be smaller but needs a search per symbol. A direct slot table needs 4096 entries per context. The 8-bit cutoff field only works because entry_size never exceeds 128 for the decoder's range of log_alpha_size.

Reuse it for any bucketed lookup: make the bucket count a power of two, derive shift and mask once per stream rather than per symbol, and lay out per-context tables at fixed power-of-two strides.

Mistakes to avoid. Using the actual alphabet size as the table width, which forces a division. Letting log_alpha_size reach 12, where entry_size becomes 1 and the scheme degenerates. Letting it drop so low that entry_size overflows the cutoff field. Validating the alphabet size only on the encoder side: the decoder must also reject counts.size() greater than max_alphabet_size and greater than table_size, as both DecodeANSCodes and InitAliasTable do. Recomputing the mask in the inner loop.
```

### Single-symbol alias table that leaves the ANS state unchanged

`lib/jxl/ans_common.cc: InitAliasTable (single_symbol branch); lib/jxl/dec_ans.h: IsSingleValueAndAdvance`. When one symbol owns all 4096 slots, every entry is built so freq = 4096 and offset = slot value. The decode step state = freq*(state>>12)+offset then returns exactly the old state. The trap: the general builder, with its fixed zero offset, cannot produce this.

```text
Problem: a context whose histogram has a single symbol carries no information. Decoding it should neither consume bits nor change the state. Then the encoder can skip such symbols, and the decoder can shortcut long runs of them. The general alias construction does not give this. The general update is freq * (state >> 12) + offset. It is the identity only if freq = 4096 and offset equals the low 12 bits of the state, and the general layout fixes the own-bucket offset at 0. The comment says it is "not straightforward (if at all possible)" to fix the general case.

How the code does it. While summing the distribution, InitAliasTable records the index of any count equal to ANS_TAB_SIZE, and ensures there is at most one. If such a symbol exists, every entry i gets: right_value = sym, cutoff = 0 (so every position takes the alias branch), offsets1 = entry_size * i, freq0 = 0 and freq1_xor_freq0 = ANS_TAB_SIZE. Lookup then gives value = sym, offset = entry_size*i + pos = the slot value itself, and freq = 0 ^ 4096 = 4096. The update becomes 4096 * (state >> 12) + (state & 4095) = state. A state of at least 2^16 stays at least 2^16, so no renormalisation bits are read.

What this enables. IsSingleValueAndAdvance looks up the current slot. If symbol.freq == ANS_TAB_SIZE (and the token needs no extra bits and is not an LZ77 symbol), it reports that a whole run of count symbols has this value. It only fills the LZ77 window and leaves the state as it is. On the encoder side, PutSymbol with freq 4096 computes v = state / 4096 and reverse_map[state % 4096] = state % 4096 (the identity, built from the same table), so the state is unchanged there too.

Cost: one extra pass over the distribution and a separate initialisation branch. No extra runtime cost.

Reuse it in any rANS or tANS coder with degenerate contexts. Build their tables so the step is the identity, then skip them in bulk. The test "freq equals the full range" is a cheap way to detect degeneracy from a table lookup alone.

Mistakes to avoid. Letting the general algorithm handle this case: it produces a valid table, but the state drifts, so runs cannot be skipped and encoder and decoder must still process every symbol. Forgetting that freq = 4096 needs a field wider than 12 bits. Not enforcing that at most one symbol has the full count, since corrupt input could claim two.
```

### Normalise empty and trailing-zero histograms before building

`lib/jxl/ans_common.cc: InitAliasTable; lib/jxl/dec_ans.cc: DecodeANSCodes`. Untrusted histograms may be empty or padded with zeros. The builder strips trailing zeros, replaces an empty distribution with one symbol of full weight, and checks the sum equals the range. The trap: a decoder that skips this can be crashed by a crafted stream.

```text
Problem: histograms come from the bitstream, so they may be empty, carry trailing zero counts, contain more symbols than the table, or not sum to the range. An alias builder that assumes clean input will index out of bounds or loop forever on the overfull/underfull stacks.

What InitAliasTable does:
1. It takes the distribution by value and pops trailing zeros, so the table width only has to cover the last symbol actually used.
2. If nothing is left, it does emplace_back(range): a placeholder symbol 0 with full weight. The comment says this ensures a valid table even for an empty alphabet, "Otherwise, a specially-crafted stream might crash the decoder." This then takes the single-symbol path.
3. JXL_ENSURE(table_size <= range) and JXL_ENSURE(distribution.size() <= table_size) bound the geometry.
4. It sums the counts and runs JXL_ENSURE(sum == range).
5. Inside the pairing loop, JXL_ENSURE(!underfull_posn.empty()) guards the pop.

Decoder side. DecodeANSCodes rejects counts.size() > max_alphabet_size, trims trailing zeros itself, and computes degenerate_symbols[c]: the last index if every earlier count is zero, and 0 for an empty histogram, "because InitAliasTable 'fixes' empty counts to contain degenerate '0' symbol". So the caller's picture of the context matches the table that was actually built. ReadHistogram rejects a computed omitted count of zero or less, so sums above the range are rejected before the builder runs.

Encoder side. ANSBuildInfoTable loops over max(1, alphabet_size_) and gives symbol index alphabet_size_ (0 when empty) freq = ANS_TAB_SIZE. This mirrors the placeholder, so the encoder's reverse map matches the decoder's table for empty streams. ComputeBest gives an empty histogram method 1 with zero symbols.

Cost: a few checks and one vector copy per table build, all outside the per-symbol loop.

Reuse it for any table built from untrusted parameters. Canonicalise the input first (trim, substitute a well-defined default for empty), then assert the invariants the algorithm needs (sum, size bounds), and keep the encoder's view of the degenerate cases identical to the decoder's.

Mistakes to avoid. Returning an error or leaving the table uninitialised for an empty histogram: a stream may legitimately reference a context that is never used, and the table memory may be read during prefetch. Checking the sum only in debug builds. Letting the encoder and decoder choose different placeholder symbols. Taking the distribution by reference and mutating the caller's copy.
```

### Encoder inverts the alias table by enumerating every slot

`lib/jxl/enc_ans.cc: ANSEncodingHistogram::ANSBuildInfoTable; lib/jxl/enc_ans.h: ANSCoder::PutSymbol`. The encoder needs the slot for each symbol and rank, the inverse of the decoder's lookup. It builds the decoder's own alias table, runs Lookup on all 4096 slots, and sets reverse_map[symbol][offset] = slot. The trap: deriving this order independently will not match the decoder.

```text
Problem: in rANS the encoder takes a symbol s with frequency f and turns state x into (x / f) * 4096 + slot. Here slot must be the slot the decoder will map back to (s, x % f). With an alias table, the ranks are defined by the build algorithm (the header's TODO says so explicitly), not by a simple cumulative layout. So the encoder cannot compute slot = cumfreq[s] + rank.

How the code does it. The encoder calls the shared InitAliasTable with the same normalised counts and log_alpha_size the decoder will use, into a stack array of ANS_MAX_ALPHABET_SIZE entries. ANSBuildInfoTable then:
1. For each symbol, sets info[s].freq_ and resizes info[s].reverse_map_ to freq. With USE_MULT_BY_RECIPROCAL it precomputes ifreq_ = ceil(2^44 / freq), where RECIPROCAL_PRECISION = 32 + 12 bits, and uses 1 for absent symbols.
2. For every i in [0, 4096), calls AliasTable::Lookup(table, i, ...) and stores reverse_map_[s.value][s.offset] = i.
Because the alias table gives each symbol exactly freq slots with distinct ranks 0..freq-1, every reverse-map cell is written exactly once.

PutSymbol first renormalises. If state >> 20 >= freq, it emits the low 16 bits and shifts. It then computes v = (state * ifreq_) >> 44 as an exact quotient for 32-bit states, r = state - v*freq, and the new state = (v << 12) + reverse_map_[r]. The decoder's update freq * (state >> 12) + offset reverses this exactly.

Cost: one pass of 4096 lookups per histogram at encode time, and 4096 uint16_t values per context split across the per-symbol vectors. Both are paid once per histogram, not per symbol.

Reuse it whenever a decoder table has an algorithm-defined order (alias tables, spread tANS tables, permuted layouts). Do not reimplement the order in the encoder. Run the decoder's own lookup over the whole domain and invert it, so both sides share one source of truth.

Mistakes to avoid. Building the table in the encoder with different input than the decoder: for example, normalised counts versus untrimmed counts give the same result here only because InitAliasTable trims internally. Using a different log_alpha_size. Using a reciprocal with too few precision bits, so x / f is off by one. Forgetting the placeholder entry for empty alphabets (the max(1, alphabet_size_) loop).
```

### Frequency stored in the entry, plus a prefetch of the next entry

`lib/jxl/dec_ans.h: ANSSymbolReader::ReadSymbolANSWithoutRefill`. A rANS decode step needs the symbol, its frequency and its rank. Putting all three in one alias entry makes it a single lookup with no second frequency table. Prefetching the entry for the next state hides latency. The trap: the prefetch assumes the next symbol uses the same context.

```text
Problem: a rANS decoding step is: slot = state & 4095, find (symbol, freq, offset) for that slot, then state = freq * (state >> 12) + offset, then renormalise. A plain design looks up the symbol in one table and the frequency in another. That makes two dependent loads per symbol, and the next step cannot start until this one's state is known.

How the code does it:
1. res = state_ & (ANS_TAB_SIZE - 1). The context table is alias_tables_ + (histo_idx << log_alpha_size_).
2. AliasTable::Lookup returns value, offset and freq together. The entry stores freq0 and freq1 XOR freq0, so the frequency of whichever symbol was selected comes from the same 8-byte load.
3. state_ = symbol.freq * (state_ >> 12) + symbol.offset.
4. Renormalisation is branchless. It always computes new_state = (state_ << 16) | PeekFixedBits<16>(). It sets normalize = state_ < 2^16, selects the state with a ternary, and calls br->Consume(normalize ? 16 : 0). The code keeps the branchy variant under #if and notes the branchless one is "about equally fast on SKX". The caller ReadSymbol refills the bit reader once before the call, which is why this path can peek 16 bits without checking.
5. Finally it computes next_res from the new state and calls AliasTable::Prefetch(table, next_res, log_entry_size_), which is hwy::Prefetch(table + (next_res >> log_entry_size)).

The prefetch is a heuristic. It uses the current context's table, but the next symbol may come from a different context. Even then a prefetch is harmless, and in runs of the same context it hides load latency. The state is in a register, so computing the address is cheap.

Cost: 4 bytes per entry for the two frequency fields, which fit in the 8-byte record anyway, and one prefetch instruction per symbol.

Reuse it for table-driven entropy decoders. Put everything the state update needs in the record that the slot lookup already fetches. Issue the next lookup's address as soon as the state is known. Make renormalisation branchless when its outcome is unpredictable.

Mistakes to avoid. Storing only the symbol and fetching the frequency from counts[symbol], a second dependent load. Prefetching before the renormalisation, which gives the wrong slot. Peeking bits without a guaranteed refill. Assuming the prefetch is free on cores where it competes for load ports: measure it.
```

### Flat histogram whose larger counts come first

`lib/jxl/ans_common.h: CreateFlatHistogram; lib/jxl/dec_ans.cc: ReadHistogram; lib/jxl/enc_ans.cc: ANSEncodingHistogram::ComputeBest`. A uniform distribution over n symbols rarely divides 4096 evenly. Encoder and decoder both rebuild it with one shared function: every count is total/n, and the first total%n symbols get one more. The trap: any other placement of the remainder desynchronises the alias tables.

```text
Problem: a flat (uniform) histogram is cheap to signal, only the alphabet size. It is often the best choice for noisy data, and ComputeBest always evaluates it as the baseline. But 4096 / n is rarely an integer, and the alias table needs exact integer counts that sum to the range. Encoder and decoder must produce bit-identical counts, or their tables and the ANS state diverge.

How the code does it. CreateFlatHistogram(length, total_count) debug-asserts 0 < length <= total_count. It fills a vector with count = total_count / length, then adds 1 to the first total_count % length entries. The result has positive counts that differ by at most 1, sum exactly to total_count, and has the larger counts first. That is the documented contract.

Both sides use it. ComputeBest calls CreateFlatHistogram(alphabet_size_, ANS_TAB_SIZE) for method 0. Encode then writes only two marker bits and alphabet_size - 1. When ReadHistogram sees the is_flat bit, it reads the alphabet size, checks alphabet_size <= range with JXL_ENSURE, and calls the same function. The encoder then resizes the vector to the original histogram's padded length ("length can be non-suitable for SIMD"). The extra zeros are harmless because InitAliasTable strips trailing zeros.

Interaction with the alias builder. With n below table_size, buckets 0..n-1 hold about 4096/n slots each and are mostly overfull, while the padded buckets n..table_size-1 are empty and underfull. So the alias pairing does real work even for a flat distribution. When n == table_size every bucket is exactly full or off by one. The single-symbol case (n == 1) gets count 4096 and takes the identity-table path.

Cost: O(n) with no division in the loop. The cost estimate for a flat code uses EstimateDataBitsFlat instead of per-count entropy.

Reuse it for any protocol where both sides must derive the same quantised distribution from a short description. Put the rule in one shared function, make the remainder placement deterministic and documented, and validate the size parameter on the decoding side before calling.

Mistakes to avoid. Rounding with floating point (4096.0 / n), which can differ between platforms and does not guarantee the exact sum. Spreading the remainder in a "nicer" pattern on one side only. Allowing length > total_count, which yields zero counts and breaks the positivity guarantee. Forgetting the decoder-side bound check, since the size comes from the bitstream.
```


## libjxl: normalising and storing histograms

### Proportional rounding onto a coarse grid, keeping used symbols nonzero

`lib/jxl/enc_ans.cc: ANSEncodingHistogram::RebalanceHistogram (initial loop)`. Raw counts must become integers on a coarse per-precision grid summing to 4096. Scale and round each count, raise every used symbol to at least 1, cap it at 4095, then floor it onto the grid. The trap: rounding can send a rare symbol to zero, and that symbol becomes undecodable.

```text
Problem. An ANS table needs a frequency for each symbol. The frequencies must be integers in [0, 4096], must add up to exactly ANS_TAB_SIZE = 4096, and must be nonzero for every symbol that actually occurs. A symbol that occurs but has frequency 0 cannot be encoded at all. In libjxl the stored counts are also restricted to a sparse set of values that depends on a precision parameter called shift (see the entry on allowed-count ladders). The first pass therefore has to produce a valid starting point that the greedy optimiser can then improve.

How the code does it. It computes norm = 4096.0 / total_count once. For each bin n it does the following:
- target = freq * norm as a double.
- count = max(round(target), freq > 0). A used symbol is forced to at least 1 and an unused symbol stays at exactly 0. Using the boolean freq > 0 as the lower bound gives one expression for both cases.
- count = min(count, 4095). No single bin may take the whole table, because single-symbol histograms are handled separately before this point. This cap also keeps every value inside the precomputed tables, which stop at 4095.
- step_log = SmallestIncrementLog(count, shift), then count &= ~((1 << step_log) - 1). This floors the count to the nearest representable value below it. The leading bit is never among the cleared bits, so a nonzero count stays nonzero.
- rest -= count tracks how much of the table is still unassigned.
- Only bins with target > 1.0 are added to the list of adjustable bins. Bins whose ideal share is 1 or less stay pinned at their minimum.
While looping, the code also records the first bin with the maximum raw frequency. That bin becomes the balancing bin that absorbs whatever does not add up (see its own entry).

Invariants. After this pass each used bin is in [1, 4095] and representable at this shift, each unused bin is 0, and rest = 4096 minus the sum. rest can be negative at this point, because forcing many rare symbols up to 1 can overshoot the table. The later greedy loop brings it back into range.

Cost. One pass over the alphabet (at most 256) with one floating-point multiply and round per bin. All later work is integer arithmetic.

When to reuse. Any quantisation of a distribution to a fixed total, such as rANS/tANS tables, arithmetic-coder frequency tables or fixed-point probability tables, where zero-probability symbols must stay distinguishable from rare ones. When values must also lie on a lattice, flooring onto it is safer than rounding to the nearest lattice point, because flooring cannot push a bin past the cap.

Mistakes to avoid. Using plain round() lets rare symbols collapse to 0. Using ceil everywhere inflates the sum badly with large alphabets. Making an unused symbol nonzero wastes table space, and it also breaks the debug invariant that original and normalised counts are zero in exactly the same places. Forgetting the 4095 cap lets one bin swallow everything and leaves the balancing bin at 0. Rounding to the grid with a mask before clamping to 1 can produce 0 if the order is wrong. Finally, the remainder has to be handled explicitly afterwards, because nothing in this pass makes the sum come out right.
```

### Implicit balancing bin that absorbs all rounding error

`lib/jxl/enc_ans.cc: RebalanceHistogram (remainder_pos/omit_pos); lib/jxl/dec_ans.cc: ReadHistogram`. Normalised counts have to sum exactly to the table size. One bin, the most frequent symbol, takes whatever is left and its value is never transmitted, because the decoder computes it as table size minus the rest. The trap: that leftover has to stay positive, and the decoder must reject anything else.

```text
Problem. After rounding, the counts almost never add up to 4096. Spreading the correction over many bins is fiddly and shifts their probabilities. The simplest exact fix is to let one bin absorb the whole difference. Because its value then follows from the others, it does not need to be stored, which saves bits.

Which bin. RebalanceHistogram picks remainder_pos, the first bin with the largest raw frequency. The relative error of a change of a few units is smallest in the largest bin. That bin also has the highest precision on the log/mantissa grid, so it cares least about being off the grid. In fact it does not need to be on the grid at all: it is stored implicitly, the encoder skips it when writing mantissa bits, and the debug check excludes omit_pos from the divisibility test. The bin is removed from the adjustable list, and rest is redefined as its height: rest += counts_[remainder_pos]. The greedy optimiser charges every change it makes to this bin (balance_inc and balance_dec are penalties computed from lg2[rest] and weighted by max_freq).

Relocation for the encoding. On the wire, the omitted bin is identified as the first bin with the largest bit width (see the bit-width entry). The widest legal width is 12, which means counts of 2048 or more. If an earlier bin already has a count of at least 2048, the balancing bin cannot be made strictly wider than it. So after the greedy loop, the code scans bins n < remainder_pos for counts_[n] >= 2048. If it finds one, the old balancing bin takes that bin's count and the balancing role moves to n. The comment says both bins should be close to 2048 in that case, so the swap costs little.

Finally counts_[omit_pos] = rest is set and the function returns rest > 0. A non-positive rest is reported as a logic error by ComputeBest.

Decoder side. In the general log-count form, ReadHistogram skips omit_pos while summing the other counts, then sets counts[omit_pos] = range - total_count. If the result is <= 0 it fails with "Invalid histogram count". The two-symbol small code also derives its second count, as range minus the first count (which is read in 12 bits). There is no positivity check on that path. None is needed, because the first count is at most 4095, so the second is always at least 1. The only rejection in the small-code path is for two equal symbols.

Cost. No extra state beyond one index. It saves up to 12 or more bits per histogram.

When to reuse. Any format that sends a distribution with a known fixed total: send all but one value and derive the last. Pick the largest value as the derived one, because it absorbs error best and costs the most to send.

Mistakes to avoid. Choosing the last symbol instead of the largest, which can give a negative remainder. Not validating the derived value on decode, which lets malicious streams build tables with zero or negative frequencies. Letting the encoder's choice of omitted bin differ from the rule the decoder uses to locate it. Forgetting that the derived bin is exempt from the grid constraint in both writer and checker.
```

### Greedy integer entropy ascent with guard and tractor penalties

`lib/jxl/enc_ans.cc: ANSEncodingHistogram::RebalanceHistogram (while loop)`. Starting from rounded counts, repeatedly apply the single grid step, up or down, that most increases sum freq*log2(count) per unit of table moved, charging the balancing bin's log change. The trap: an infeasible remainder must be pulled back by penalty settings, or the loop stalls invalid.

```text
Problem. Given representable counts with a fixed total, maximise the expected log-likelihood sum_n freq[n] * log2(count[n]). That is the same as minimising the coded size of the data. Every count must stay on its grid, and the balancing bin must end up in (0, 4096).

State. Each adjustable bin holds freq, bin_ind, and count_ind, which is an index into the descending ladder of allowed counts for this shift. Decrementing count_ind moves to the next larger count and incrementing it moves to the next smaller one. Each ladder slot k stores delta_lg2, the fixed-point log2(count[k-1]/count[k]), and step_log, the log2 of the gap to the next larger value.

Scores. Gain of growing bin a: freq*delta_lg2[ind] - balance_inc[step_log]. Gain of shrinking: freq*delta_lg2[ind+1] - balance_dec[step_log], read as a loss, so a negative value is good. balance_inc[log] = max_freq*(lg2[rest] - lg2[rest - 2^log]) is the price the balancing bin pays for giving up 2^log units. balance_dec is the matching gain. Candidates are compared per unit of table moved by shifting the score right by step_log, which is cheap integer normalisation. Truncation is accepted.

Guards and tractors. The penalties are recomputed on every iteration from rest:
- rest >= 4096: inc penalty 0 (growing is free) and dec penalty 0 (shrinking is never profitable), so rest is pushed down.
- 1 < rest < 4096: normal penalties. A step that would make rest <= 0 or >= 4096 gets the inc penalty INT64_MAX or the dec gain 0. These guards forbid it.
- rest <= 1: inc penalty INT64_MAX (forbidden) and dec gain INT64_MAX, so shrinking always looks profitable and rest is pulled up.
Inside the ladder, the max-count slot has delta_lg2 0 and the zero-count slot has delta_lg2 INT32_MAX. These sentinels block steps beyond the ends.

Loop. Take max_element by IncLess. If its gain is > 0, apply it (rest -= step). Otherwise take min_element by DecLess. If its value is >= 0, stop. Otherwise apply it (rest += step). Each step either strictly increases the objective or moves rest toward feasibility, so the loop terminates. Afterwards the counts are written back from the ladder.

Arithmetic. lg2 values are scaled so that log2(4096) maps to 2^31 and fit in int32. Products with frequencies fit in int64. The only floating point is the initial rounding.

Cost. Each iteration is O(alphabet) because of max_element. The number of iterations is roughly the distance from the rounded start, which is small. A heap would scale better, but for at most 256 bins a linear scan is simpler.

When to reuse. Constrained discrete allocation with one slack variable, such as bit allocation or quota rounding, where the objective is separable and concave per item. As the code comments note, it is greedy, not a global optimum.

Mistakes to avoid. Comparing raw gains instead of per-unit gains, which favours large steps. Forgetting to charge the slack bin. Testing the forbidden-step guard only once instead of on every iteration. Overflow in int32 products.
```

### Precomputed ladders of representable counts per precision

`lib/jxl/enc_ans.cc: AEH::allowed_counts initializer and SmallestIncrementLog`. An optimiser needs the next larger or smaller value a log-plus-mantissa code can represent, plus its log gain. A static table per precision lists representable counts in descending order, with step size, log gap and a reverse index. The trap: forgetting the sentinel slots at both ends.

```text
Problem. Counts are stored as an exponent plus a variable number of mantissa bits, so only some integers below 4096 are representable at a given shift. A local search over counts keeps asking three questions: what is the next representable value up or down, how big is the step, and how much does log2 change. Recomputing these on every step is wasteful and easy to get wrong.

Representability. SmallestIncrementLog(count, shift) returns drop_bits = floor_log2(count) - GetPopulationCountPrecision(floor_log2(count), shift). These are the low bits that must be zero. A count is representable when count & ((1 << drop_bits) - 1) == 0, and flooring to the grid is count & ~((1 << drop_bits) - 1).

Table construction. The table is built once, statically. For each shift from 0 to 11, the code walks i downward from 4095 to 0, computes curr = i floored to the grid, and skips curr if it equals the previous value. Each distinct value goes into the next slot:
- ac[slot].count = curr
- ai[curr] = slot, a reverse index from count to slot
- ac[slot].delta_lg2 = round(2^31 * log2(prev/curr) / 12), the fixed-point log gain of moving up to the previous (larger) slot
- ac[slot].step_log = floor_log2(prev - curr)
Sentinels: slot 0 (the largest count) has delta_lg2 = 0 and step_log = 0, so it cannot grow. The zero slot has delta_lg2 = INT32_MAX, so shrinking a used bin to zero looks catastrophically bad. The struct packs count and step_log as 16-bit bitfields next to an int32 delta.

Use. RebalanceHistogram looks up ai[count] once per bin, then moves by ++ or --count_ind. It reads the step from ac[...].step_log and the gain from delta_lg2, with no division or log calls inside the loop.

Why only 12 shifts. method_ = min(shift, 11) + 1, and the comments note that shifts 11 and 12 produce the same table, because at shift 11 every count is already exact. Single-bin histograms are excluded beforehand, so 4095 is a sufficient upper limit.

Cost. 12 x 4096 entries of 8 bytes plus a 12 x 4096 uint16 index, about 500 KB built at static-initialisation time. In this file it is built through make_unique and then copied into the static const. That is acceptable for an encoder, but too heavy for a tiny decoder.

When to reuse. Any search over values restricted to a nonuniform lattice, such as floating-point-like quantisers, log-domain codebooks or mini-float formats, where neighbours and log ratios are queried in an inner loop. Precompute the sorted lattice, the reverse index and the deltas.

Mistakes to avoid. Storing the delta toward the wrong neighbour; here it always points toward the larger value and dec steps read slot ind+1. Omitting the sentinels, which leads to out-of-range moves. Letting the representability rule in the table drift from the one in the writer and reader. They share GetPopulationCountPrecision for exactly this reason.
```

### Counts coded as log class plus precision-limited mantissa

`lib/jxl/ans_common.h: GetPopulationCountPrecision; lib/jxl/enc_ans.cc: Encode; lib/jxl/dec_ans.cc: ReadHistogram`. Counts are stored as floor(log2)+1 under a fixed prefix code, followed by mantissa bits whose number grows with magnitude and with a tunable shift sent per histogram. The trap: encoder, decoder and normaliser must use one shared precision function, or streams silently decode to different counts.

```text
Problem. A histogram with up to 256 counts in [0, 4096] is expensive to store exactly. Small counts barely affect compression, so their low bits are not worth sending. Large counts matter more. A per-histogram knob lets the encoder trade header bits against data bits.

Precision rule. GetPopulationCountPrecision(logcount, shift) = max(0, min(logcount, shift - ((12 - logcount) >> 1))). With shift 0 everything is a power of two. As shift grows, larger counts gain mantissa bits first. Small logcounts lose roughly one bit for every two binary orders of magnitude below 4096. At shift 11 every count is exact.

Shift header. The encoder stores method = shift + 1, which lies in 1..12, with a capped Elias-gamma-like code. Let log = floor_log2(method). It writes log one-bits, then a terminating 0 unless log equals floor_log2(13) = 3, then the low log bits of method. The decoder reads up to 3 ones and computes shift = (ReadBits(log) | 1 << log) - 1. It rejects shift > 13.

Width stream. For each symbol, bit_width = floor_log2(count) + 1, or 0 for an absent symbol. It is written with a static prefix code: kBitWidthLengths/kBitWidthSymbols give 3 bits for widths 6 to 10 and longer codes for rare widths. Index 13 (ANS_LOG_TAB_SIZE + 1) is reserved as the run-length symbol. The decoder peeks 7 bits and looks up the 128-entry huff table of {length, value}. It consumes the length and sets logcount = value - 1, where -1 means zero.

Mantissa stream. After all widths, if shift != 0, the encoder writes for each nonzero, non-omitted symbol with bit_width > 1: bitcount = precision(bit_width - 1, shift), drop = logcount - bitcount, value (count >> drop) - (1 << bitcount) in bitcount bits. The leading 1 is implicit. The decoder rebuilds count = (1 << code) + (ReadBits(bitcount) << (code - bitcount)). With shift == 0 or code == 0 it uses 1 << code and reads nothing. Bins covered by a run are skipped in both passes.

Invariant. A count is only written if its dropped bits are zero. Encode asserts this, and the normaliser guarantees it by building on the same precision function. Writing all widths first and all mantissas second lets the decoder find the omitted bin before reading any mantissa.

Cost. Widths cost about 3 to 5 bits each, and mantissas cost 0 to 11 bits depending on shift. Decoding is one table lookup per width.

When to reuse. Storing frequency tables, quantisation tables or any magnitude list where relative precision matters more than absolute precision: a mini-float with a global precision dial.

Mistakes to avoid. Sending the implicit leading 1. Including the omitted bin or run-covered bins in the mantissa pass. Making the precision depend on bit_width on one side and on logcount on the other; the encoder passes bit_width - 1 for this reason. Choosing a gamma code that cannot express the largest method.
```

### Marking the omitted bin as the first maximal width

`lib/jxl/enc_ans.cc: ANSEncodingHistogram::Encode (omit_width)`. The decoder must find the bin whose count is implied without spending an index on it. The encoder inflates that bin's width so it is the first maximal width, and the decoder takes the first strict maximum. The trap: the inflated width may not collide with the reserved run-length symbol.

```text
Problem. The balancing bin's count is not transmitted, but the decoder still needs to know which bin it is. Sending its position explicitly would cost about 8 bits. The bit-width stream is sent anyway, so the position can be hidden in it.

Rule shared by both sides. The decoder scans the widths in order and keeps omit_pos as the first index whose logcount is strictly greater than every earlier one: `if (logcounts[i] > omit_log) { omit_log = logcounts[i]; omit_pos = i; }`. Run-length symbols are skipped. So the omitted bin is the first occurrence of the maximum width.

Encoder construction. Every other nonzero bin gets its true width, floor_log2(count) + 1. The omitted bin gets omit_width = max over other bins of (bit_width[i] + (i < omit_pos ? 1 : 0)), starting from a floor of 10. An earlier bin with the same width would win the first-maximum test, so the omitted bin must be strictly wider than all earlier bins and only at least as wide as later ones. The +1 for earlier bins expresses exactly that. The floor of 10 is chosen because widths 6 to 10 all have 3-bit codes in kBitWidthLengths, so 10 is the largest cheap width and leaves the most room. The width written for the omitted bin is purely a marker. Its real count comes from the subtraction, and the mantissa pass skips it.

Collision. The largest real width is 12 (counts 2048 to 4095), and code 13 is the run-length marker. If a bin before the omitted one already has width 12, omit_width would have to be 13, which is impossible. RebalanceHistogram prevents this. After optimisation it looks for the first n < remainder_pos with counts_[n] >= 2048 and makes that bin the omitted one. The old balancing bin takes the count that n had. The comment argues both are near 2048, so little is lost.

Decoder validation. If no width was found, omit_pos < 0 and the histogram is rejected. A run-length symbol directly after omit_pos is also rejected, because runs must not copy the omitted bin's count. The encoder correspondingly breaks runs at omit_pos and omit_pos + 1.

Cost. Zero extra symbols. At most a slightly longer code for one width.

When to reuse. Whenever a decoder must single out one element of a transmitted list: encode the choice as a canonical extremum (first maximum, last minimum) of something already sent, and adjust that element's sent value, which does not matter anyway, to make it the extremum.

Mistakes to avoid. Using >= instead of > on one side only, which flips first versus last occurrence. Not giving the tie-breaking +1 to earlier bins. Forgetting that the inflated value must stay inside the legal symbol range. Letting runs start or continue across the marked bin.
```

### Run-length escape inside a prefix-coded width stream

`lib/jxl/enc_ans.cc: Encode (same[], kMinReps); lib/jxl/dec_ans.cc: ReadHistogram (rle)`. Long stretches of identical counts are shortened by writing the first value, then a reserved escape symbol and a variable-length extra repeat count. Runs compare full counts, so the copies also skip mantissa bits. The trap: runs must stop at the omitted bin and its successor.

```text
Problem. Flat or plateaued regions of a histogram produce many identical counts. Coding each width and mantissa separately wastes bits.

Encoder. It precomputes `same[]`. Walking i from 1 to alphabet_size, it closes the current run starting at `last` whenever counts_[i] != counts_[last], or i == alphabet_size, or i == omit_pos, or i == omit_pos + 1. Closing a run stores same[last] = i - last. Only the first element of each run holds the length. When writing widths, it emits bin i's width normally. If same[i] >= kMinReps (5), it then emits the escape symbol (prefix-code index ANS_LOG_TAB_SIZE + 1), writes same[i] - 5 with StoreVarLenUint8, and skips i ahead by same[i] - 1. The mantissa pass skips the same way, so repeated bins send no mantissa either.

Decoder. In the width loop, an escape decodes to logcount == ANS_LOG_TAB_SIZE. It reads rle_length, records same[i] = rle_length + 5 at the escape's position, and advances i by rle_length + 3, so the loop's ++ lands just past the run. The escape occupies the slot of the second element of the run; the run started at i - 1. In the reconstruction loop, when same[i] is set, numsame = same[i] - 1 and prev = counts[i - 1]. The following numsame positions copy prev. Because the copies are of the fully reconstructed count, mantissa included, equality in the encoder must be on full counts, not on widths alone, and that is what it compares. The decoder also rejects an escape right after omit_pos, since the omitted bin's count is unknown until the end.

Why the minimum of 5. The escape costs a 7-bit code plus at least 1 bit of length. Below 5 repeats, coding the widths directly (often 3 bits each, plus mantissas) is about as cheap.

Why the omit boundaries. The omitted bin's width is an inflated marker, not its real class, and its count is filled in last. A run that included it, or started from it, would copy a wrong value. The comment calls this too complex to handle in the decoder.

Cost. One pass to build same[], O(alphabet). StoreVarLenUint8 caps a run at 255 + 5, which is enough for a 256-symbol alphabet.

When to reuse. Any table serialisation with plateaus, such as code-length lists or quantisation matrices: reserve one symbol in the per-element alphabet as an escape, use a minimum run length to set the break-even point, and keep runs away from elements with special semantics.

Mistakes to avoid. An off-by-one in the skip arithmetic (the +3 versus +5 relationship). Comparing only widths, so copies get the wrong mantissas. Emitting mantissa bits for run-covered bins. Letting a run reach the end-derived bin.
```

### Dedicated short forms: empty, one symbol, two symbols, flat

`lib/jxl/enc_ans.cc: ComputeBest and Encode; lib/jxl/ans_common.h: CreateFlatHistogram; lib/jxl/dec_ans.cc: ReadHistogram`. Degenerate and uniform histograms get tiny headers: one or two symbol indices, a single 12-bit split, or just the alphabet size, with counts rebuilt by a shared function. The trap: encoder and decoder must rebuild flat counts identically, and corrupt two-symbol headers must be rejected.

```text
Problem. Many context histograms are empty, single-valued, binary or nearly uniform. Sending a full log-count table for them wastes most of the header.

Layout. The first bit is the small-code flag.
- Small code (1): one bit for num_symbols - 1, then each symbol index as VarLenUint8. With two symbols, counts[symbols[0]] follows in 12 bits, and the decoder sets the second count to 4096 minus it. With one symbol the count is the full 4096. An empty histogram is written as small code, 1 symbol, index 0 (VarLenUint8(0) is one bit), and costs 3 bits; ComputeBest hard-codes cost 3 for it. The decoder rejects two equal symbols.
- Otherwise a flat bit follows. Flat (1): VarLenUint8(alphabet_size - 1) and nothing else. Both sides call CreateFlatHistogram(length, 4096): every entry gets total/length, and the first total % length entries get +1. The counts are positive, differ by at most 1, sum exactly to 4096, and the larger ones come first. The decoder checks alphabet_size <= range.
- Otherwise the general log-count form follows.

VarLenUint8. Zero is one 0 bit. Otherwise a 1 bit, 3 bits of nbits = floor_log2(n), then nbits bits of n - 2^nbits. The decoder maps nbits == 0 back to 1. That is 1 to 11 bits for 0 to 255. VarLenUint16 uses a 4-bit nbits field.

Choosing. ComputeBest always prices flat first, as header bits from a dry run plus total * log2(alphabet_size) data bits. That is the baseline. If exactly one symbol is used it returns that form immediately; its data cost is zero, since a 4096/4096 symbol costs nothing. With two or more symbols it tries the normalised forms and keeps whichever total cost is lower than the best so far, flat included. Encode picks small code whenever num_symbols <= 2 and the method is not flat.

Decoder consequence. With a single-symbol distribution, InitAliasTable builds a table that leaves the ANS state unchanged, and DecodeANSCodes records a degenerate symbol per histogram for that case.

Cost. 3 bits for empty. About 4 to 12 bits for one or two symbols plus 12 bits for the split. Flat costs about 4 to 13 bits regardless of alphabet size.

When to reuse. Any adaptive table format: reserve short escapes for the cases that dominate in practice, and rebuild parametric tables through one function compiled into both encoder and decoder, never through two separate implementations.

Mistakes to avoid. Distributing the flat remainder differently on the two sides, for example to the last entries. Allowing a flat alphabet larger than the table. Not rejecting duplicate symbols in the two-symbol form, which would give one symbol two counts. Treating a flat code's data cost as entropy instead of log2(alphabet_size) per symbol.
```

### Fixed-point log table for histogram cost, priced with a dry-run writer

`lib/jxl/enc_ans.cc: AEH::lg2, EstimateDataBits, EstimateDataBitsFlat, SizeWriter use in ComputeBest`. Choosing a histogram form needs header bits plus data bits. Price data from an integer log2 table scaled so log2(4096) is 2^31, and price headers by running the real encoder into a bit counter. The trap: header estimates maintained separately from the writer drift out of date.

```text
Problem. To compare candidate encodings fairly, the encoder needs total cost = header bits + payload bits. The payload cost for actual frequencies f_i coded with table counts c_i is sum f_i * (12 - log2 c_i). This is evaluated for many candidates and must be fast and deterministic.

Log table. lg2[i] = round(ldexp(log2(i) / 12, 31)) for i in 1..4096, with lg2[0] = 0 (harmless, because only bins with zero frequency hit it). The scale makes lg2[4096] exactly 2^31, so every entry fits in uint32 and differences fit in int32. The same scale is used for the ladder delta_lg2 values, so the optimiser and the cost estimate agree.

Data cost. EstimateDataBits sums histo.counts[i] * int64(lg2[counts_[i]]) over the alphabet and returns (total_count - ldexpf(sum, -31)) * 12. This equals sum f_i * 12 * (1 - log2(c_i)/12) = sum f_i * -log2(c_i/4096). The products are int64, and the final scaling by 2^-31 is exact in binary. EstimateDataBitsFlat computes lg2[len] * 12 * total * 2^-31 = total * log2(len), the cost of a uniform code.

Header cost. SizeWriter (enc_ans.h) is a struct whose Write(n, bits) just does size += n. Encode is a template over the writer, so ComputeBest calls the real Encode(&writer) and reads writer.size. The estimate is therefore always exactly what the real BitWriter would emit, including run-length decisions, omitted-bin width inflation and the gamma-coded shift.

Consumers. ComputeBest stores cost_ = header + data for each candidate. Histogram::ANSPopulationCost runs ComputeBest with the kFast strategy and is used to judge histogram clustering. BuildAndStoreANSEncodingData returns ceil(cost).

Cost. One table of 4097 uint32. Data cost is one multiply-add per symbol. Header cost is one encode pass without touching memory.

When to reuse. Any encoder that chooses among serialisation options by size. A templated writer with a counting implementation is a cheap, exact and maintenance-free way to measure a header. Fixed-point logs avoid float nondeterminism and are faster in tight comparisons.

Mistakes to avoid. Using natural log or forgetting the 12-bit table offset. Letting int32 overflow when multiplying large frequencies by log values. Computing a hand-written header-size formula that misses run-length or escape cases. Pricing flat codes with the histogram's entropy instead of log2(alphabet). Indexing lg2 with a count of 4096 for anything other than the single-symbol case.
```

### Trying several precision settings and keeping the cheapest

`lib/jxl/enc_ans.cc: ANSEncodingHistogram::ComputeBest (try_shift, strategies)`. Several quantisation precisions are tried by normalising and pricing each, keeping the cheapest, with the flat code as baseline. Effort levels choose which precisions to try. The trap: a candidate that fails to normalise must become an error, and the result must be validated against the original histogram.

```text
Problem. The shift parameter trades header size, meaning mantissa bits per count, against how closely counts match the data. The best value depends on the alphabet size, the sample count and the shape of the distribution, so the encoder searches for it.

Mechanics. ComputeBest first builds `result` as the flat code with its full cost, or returns early for an empty or single-symbol histogram. It then copies result into `normalized` and defines a lambda try_shift(shift):
- set method_ = min(shift, 11) + 1, since shifts 11 and 12 are identical;
- call RebalanceHistogram(histo), and fail with a logic error if it returns false (non-positive balancing bin);
- compute cost = dry-run Encode size + EstimateDataBits(histo);
- if the cost is lower than result.cost_, copy normalized into result.
The candidate object is reused, and only improvements are copied out.

Strategies (HistogramParams::ANSHistogramStrategy):
- kPrecise (the default in enc_ans_params.h) tries every shift from 0 to 11.
- kApproximate tries 0, 2, 4, ..., 12.
- kFast tries 0, 6 and 12, the two extremes and the middle.
Clustering cost queries (ANSPopulationCost) always use kFast. Final encoding uses whatever the parameters say, and some faster modes set kFast or kApproximate. That keeps the inner clustering loop cheap and spends effort only on the final tables.

Post-conditions checked in debug builds. Counts are non-negative. For non-flat methods, a count is zero exactly where the input count is zero. Every non-omitted count is divisible by 2^drop_bits for the chosen shift. Padding beyond the alphabet (Histogram counts are rounded up in size for SIMD) stays zero. The total is 4096 unless the input was empty. The flat candidate's counts vector is resized to histo.counts.size() so it has the same padded length.

Cost. One normalisation and one dry-run encode per tried shift: 12, 7 or 3 times, each O(alphabet x iterations).

When to reuse. Whenever a codec has a small discrete parameter with a size trade-off that cannot be predicted well. Enumerate it, price each option with the true serialiser, and keep the best. Offer coarse subsets as speed levels, and use the coarsest one inside search loops that only need relative costs.

Mistakes to avoid. Comparing candidates on data cost only, which always favours maximum precision. Forgetting the flat baseline, which often wins for small samples. Silently skipping a candidate whose normalisation failed, which hides bugs. Not making the stride sets include both extremes. Letting the cost used for clustering decisions come from a different code path than the one used for encoding.
```


## libjxl: hybrid integer coding and LZ77 in the entropy stream

### Hybrid integer split: exponent and selected mantissa bits in the token

`lib/jxl/dec_ans.h: HybridUintConfig::Encode`. Entropy-coding large integers needs a small alphabet. Values below 2^E become tokens directly. Larger values put their bit length, M leading mantissa bits and L lowest bits in the token and send the middle bits raw. Trap: the invariant E >= M+L, otherwise the raw-bit count goes negative.

```text
Problem: residuals, lengths and distances can be very large, but an entropy coder (ANS or prefix codes here) wants an alphabet of at most a few hundred symbols, with a distinct symbol for every value that has its own statistics. The hybrid uint splits each value into a token, which is entropy-coded, and some raw bits, which are written verbatim. Under this split small values get exact statistics and large values are coded by magnitude class.

How Encode works. The config has split_exponent E, split_token = 1<<E, msb_in_token M and lsb_in_token L. If value < split_token, then token = value and nbits = 0. Otherwise n = FloorLog2Nonzero(value) and m = value - 2^n (the mantissa without the implicit leading 1). Then:
  token = split_token + ((n - E) << (M+L)) + ((m >> (n-M)) << L) + (m & ((1<<L)-1))
  nbits = n - M - L
  bits = (value >> L) & ((1<<nbits)-1)
So the token packs three fields: the exponent class (n-E), the M bits just below the leading 1, and the L lowest bits. The raw bits are whatever sits between those two groups. The constructor DASSERTs E >= M+L. Because value >= 2^E, n >= E, so nbits >= 0, and split_token is a multiple of 2^(M+L), which keeps the field packing aligned. The header comment works through (4,2,0): 16 and 17 both give token 16 with 2 raw bits, 20 gives token 17, and 65535 gives token 63 with 13 raw bits.

What each parameter buys. E sets how many small values are coded exactly. A larger E gives better modelling of the common range but a bigger alphabet and sparser statistics (the header comment reports that 3 or 4 is usually best, with 4 better for larger images). M adds precision to the magnitude: with M=2 each power-of-two class is split into 4 sub-buckets whose probabilities are modelled. L moves the low bits into the token. That pays off when the low bits are skewed, for example the sign bit after zigzag packing or parity in near-lossless data (the candidate list comments these as 'add sign' and 'add sign+parity'). Degenerate settings are useful too: (0,0,0) is an Elias-gamma-like 'varlenuint' where the token is just the bit length, and (7..12,0,0) is near-direct coding.

Cost: one FloorLog2 (a count-leading-zeros instruction) and a few shifts per value. The token alphabet grows by 2^(M+L) per extra bit of magnitude, so the alphabet limit bounds how large M+L can be for a given value range.

Reuse it whenever you entropy-code integers with a heavy tail: prediction residuals, run lengths, match distances, coefficient magnitudes. It is better than plain Elias/Golomb coding because the token statistics adapt to the data. Do not use it for values that are uniformly distributed over a wide range, where raw bits are already optimal.

Mistakes to avoid: forgetting that the M mantissa bits are taken from just below the leading one, i.e. m >> (n-M), not from the top of a fixed-width word. Taking the raw bits from value instead of value >> L, which would duplicate the low bits. Using 1 << nbits in 32-bit arithmetic when nbits can approach 31 (the code uses 1UL). Allowing configs with M+L > E.
```

### Branch-light hybrid uint decode with a clamped bit count

`lib/jxl/dec_ans.h: ANSSymbolReader::ReadHybridUintConfig`. Rebuilds the integer from the token and the raw bits by reversing the split field by field. The raw-bit count is masked with &31 instead of being checked, so a hostile stream cannot cause an undefined shift on the hot path. Trap: the masked value is not a validation; corruption must be caught elsewhere.

```text
Problem: decoding has to be fast (it runs once per pixel residual) and safe against malicious input, and it must invert HybridUintConfig::Encode exactly for every value.

Steps. If token < split_token, return token: this fast exit covers most symbols. Otherwise:
  nbits = E - (M+L) + ((token - split_token) >> (M+L))
recovers the exponent class, because Encode added (n-E) << (M+L) and the leftover in-token fields are smaller than 2^(M+L). Then low = token & ((1<<L)-1) takes the in-token low bits, and token >>= L. The M mantissa bits are token & ((1<<M)-1). This works without subtracting split_token first because split_token = 2^E is a multiple of 2^(M+L), so the subtraction does not disturb the low M+L bits. The value is then
  ((((1<<M) | mant) << nbits) | raw) << L | low
where raw is PeekBits(nbits) followed by Consume(nbits). The implicit leading one is restored as 1<<M above the mantissa. The template parameter on BitReader lets the same routine serve the main reader and other readers.

The robustness trick: a corrupt or adversarial histogram can contain tokens whose implied nbits exceeds 32, and with LZ77 such histograms can be legitimate (the comment notes this). Instead of branching to an error, the code does nbits &= 31. That keeps PeekBits and the shifts defined at the cost of a garbage value, and it leaves a TODO to mark the reader unhealthy. Separately, ANSCode::UpdateMaxNumBits computes at histogram-decode time the largest possible result width for each symbol actually present: split_exponent for direct tokens, and M + L + nbits + 1 otherwise, with LZ77 length symbols mapped to the length config. Callers can therefore reject streams that would overflow their pixel type once, up front, instead of per symbol.

The callers also refill once per symbol: ReadHybridUintClusteredInlined does a single br->Refill() that covers both the entropy symbol and the PeekBits of the raw bits, so the bit reader is guaranteed enough buffered bits for both without a second check.

Cost: a compare, a few shifts and masks, and one peek/consume. There is no data-dependent loop.

Reuse this pattern (mask the shift amount on the hot path, validate ranges once when tables are built) in any decoder where per-symbol error checks would dominate. Do not use it as your only defence: the masked value is wrong, so something downstream (a bounds check, a final ANS state check, an unhealthy flag) must still reject the stream.

Mistakes to avoid: subtracting split_token before extracting the low fields while assuming alignment that does not hold if E < M+L. Forgetting the implicit leading 1. Ordering the shifts so that the low L bits end up above the raw bits instead of below them. Reading raw bits before the entropy symbol when the encoder wrote them after (here the ANS encoder writes in reverse so that the decoder reads the symbol first, then the bits).
```

### Choosing the integer split per clustered context by trial costing

`lib/jxl/enc_ans.cc: EntropyEncodingData::ChooseUintConfigs`. Which hybrid-uint parameters suit a context depends on its data. After clustering, every candidate config is tried on each histogram's values and the one with the lowest histogram cost plus raw bits plus signalling bits is kept. Trap: candidates whose largest token would collide with LZ77 length symbols are invalid.

```text
Problem: one split does not fit all contexts. Smooth residuals favour a large E. Sign- or parity-skewed data favours L > 0. Context-map indices favour (2,0,1). The format allows one HybridUintConfig per clustered histogram, so the encoder must choose one for each.

Steps. First, the values are regrouped by destination histogram. One pass counts tokens per histogram (with separate slots for LZ77 length tokens, offset by num_histo), prefix sums give offsets, and a second pass scatters token.value into a contiguous 'transposed' array. This gives each histogram a dense value array that can be re-tokenized cheaply many times. MaxValue per histogram is computed as well.

Second, for each histogram h and each candidate config, the maximum value is encoded and tok |= cfg.LsbMask(), which gives the largest token the config could emit for this data. The config is skipped if that token reaches ANS_MAX_ALPHABET_SIZE, or, when LZ77 is enabled, reaches lz77.min_symbol, because token values from min_symbol up mean 'LZ77 length'. Otherwise EstimateTokenCost tokenizes the whole array (a Highway SIMD routine that derives the exponent from a float conversion, with special handling above 2^22) and returns the total raw-bit count. The tokens fill a fresh Histogram, and the cost is
  ANSPopulationCost(histogram) + extra_bits + CeilLog2(E+1) + CeilLog2(E-M+1)
where the last two terms approximate the header bits needed to signal the config. The winner replaces both uint_config[h] and the clustered histogram itself (via swap), so the histogram that is later written matches the chosen tokenization.

Third, the LZ77 length tokens are added into each histogram at offset min_symbol with the fixed length config. log_alpha_size is then the smallest power of two (at least 2^5) that covers the largest token, and the code checks that it fits the format limit.

The candidate list depends on effort: kBest tries 28 configs (variants around E = 3 to 6, near-lossless ones, varlen (0,0,0), (2,0,1), direct (7..12,0,0)), kFast tries 4, and the other methods or streaming mode keep the default from params.UintConfig().

Cost: number of configs × number of values, which is why the tokenization is vectorized and the data transposed once. Note the trade-off it captures: a finer split lowers raw bits but adds histogram header cost and dilutes statistics. Only the full population cost (header plus data) sees both sides.

Reuse it whenever a format lets you signal per-context binarization parameters: try a small curated set and measure the real coded size, not entropy alone.

Mistakes to avoid: costing configs on the unclustered histograms and then writing clustered ones. Forgetting the signalling cost, which biases the choice toward exotic configs on tiny contexts. Not reserving the token range used by escape and LZ77 symbols. Computing the maximum token from the max value without OR-ing in the L-bit mask, which underestimates the alphabet.
```

### Compact config serialization with dependent field widths

`lib/jxl/enc_ans.cc: EncodeUintConfig; lib/jxl/dec_ans.cc: DecodeUintConfig`. The (E, M, L) triple is signalled with each field's width bounded by the fields already sent: log2(log_alpha_size+1), then log2(E+1), then log2(E-M+1) bits. Configs that make M and L meaningless are cut short. Trap: the decoder must check M <= E before using it to size the next read.

```text
Problem: every clustered histogram carries a HybridUintConfig in the header. There can be many histograms and many small groups in a file, so the header should be as small as possible, and the decoder must not be driven into an invalid state by these few bits.

Encoding. split_exponent is written in CeilLog2Nonzero(log_alpha_size + 1) bits, since a split exponent larger than log2 of the alphabet makes no sense. If split_exponent == log_alpha_size, nothing more is written: every symbol of the alphabet is then a direct token, so M and L never come into play. Otherwise msb_in_token is written in CeilLog2Nonzero(E + 1) bits (M can be 0..E), and lsb_in_token in CeilLog2Nonzero(E - M + 1) bits (L can be 0..E-M). The width of each field is the minimum that can express its legal range given the earlier fields, so no code point is spent on a value the format forbids. The LZ77 length config uses the same routine with a fixed log_alpha_size of 8.

Decoding mirrors this, with checks placed where they matter. After reading M, it fails immediately if M > split_exponent. A truncated width like CeilLog2(E+1) can still represent values above E (for E = 4 the 3-bit field reaches 7), and E - M + 1 would otherwise underflow when computing the width for L. After reading L it checks L + M <= E, which is the constructor's invariant. Only then is the config constructed.

The encoder's cost model in ChooseUintConfigs adds approximately these same widths (CeilLog2(E+1) + CeilLog2(E-M+1)) so the trial costing sees the header price of each candidate.

Cost: a handful of bits per histogram and no tables.

Reuse it for any small structured header where later fields are constrained by earlier ones: write fields in dependency order and size each to its remaining legal range. Also short-circuit fields that the earlier values make irrelevant.

Mistakes to avoid: computing a field width from an unvalidated earlier field. The comment explicitly says the check on M has to happen before its value is used to read more bits, otherwise a bad M yields a wrapped width and a desynchronized stream. Making encoder and decoder disagree on the short-circuit condition (both use split_exponent == log_alpha_size, where log_alpha_size is the one actually signalled, so streaming mode and prefix-code mode must pass the same value to both sides). Leaving the final M+L <= E check out because each field was checked individually.
```

### LZ77 lengths and distances as tokens of the same entropy stream

`lib/jxl/enc_ans.cc: BuildAndEncodeHistograms; lib/jxl/dec_ans.h: ReadHybridUintClusteredInlined`. Adding LZ77 without a second bitstream: symbols at or above min_symbol in any context's alphabet mean a copy length, with their own hybrid config, and the distance follows in one extra dedicated context. Trap: literal configs must never produce tokens that reach min_symbol.

```text
Problem: an image codec's context-modelled residual stream sometimes contains long repeats (flat areas, repeated patterns, rows equal to the row above). The aim is to exploit them without separate streams or flags per symbol, and with no cost when LZ77 is off.

The design. LZ77Params holds enabled, min_symbol (224 by default for ANS, 512 for Huffman, 2048 in fuzzer mode; serialized as a U32 with presets 224/512/4096) and min_length (presets 3, 4, 5+2 bits, 9+8 bits). It also holds a length HybridUintConfig and a nonserialized distance-context index. On the encoder side, a Token carries is_lz77_length. When building histograms and when writing, such a token is encoded with lz77.length_uint_config and then shifted: tok += min_symbol. The length token goes into the histogram of the context the literal would have used, so copy probability is modelled per context. The distance token follows in context num_contexts, a new context appended when LZ77 is enabled (num_contexts += 1). The decoder adds it the same way in DecodeHistograms and finds its cluster as context_map->back().

Decoding: read a token in the current clustered context. If token >= lz77_threshold_ (= min_symbol; when LZ77 is off it is initialized to 1<<20, above any symbol, so the comparison never fires), decode length = ReadHybridUintConfig(length_config, token - min_symbol) + min_length. Then read a distance token in lz77_ctx_ with that context's own config, map the distance (special codes, see a separate entry), and switch into copy mode. Otherwise the token is a literal decoded with configs[ctx]. Each literal is also appended to the ring window. A template parameter uses_lz77 compiles the check out entirely when unused, and the LZ77 variant is deliberately not inlined (ReadHybridUintClusteredMaybeInlined) to keep the common path tight.

Invariants: literal tokens in every context must be below min_symbol (ChooseUintConfigs rejects configs that violate it, and the encoder raises log_alpha_size to 8 when LZ77 is on). The length is stored minus min_length. The distance context must be the last one.

Cost: one compare per symbol on the decode path, a 4 MiB window (1<<20 uint32) allocated only when enabled, and a write into it per decoded value.

Reuse it whenever you have a context-modelled token stream and want occasional copies: reserve the top of the alphabet for an escape and append one context. Compared with Deflate, which merges literal and length alphabets globally, this keeps per-context modelling of when copies happen.

Mistakes to avoid: forgetting to account the extra distance context in clustering and the context map. Letting length tokens reuse the literal config. Placing the copied values outside the window, so later copies cannot reference them. Note that a copy yields its first value right away within the same call: the decoder returns one value per call, copy or not.
```

### Decoder copy state machine over a power-of-two ring window

`lib/jxl/dec_ans.h: ANSSymbolReader::ReadHybridUintClusteredInlined`. Serves LZ77 copies one value per call so callers keep a symbol-at-a-time interface, using a 2^20 ring buffer indexed with a mask. Invalid distances are clamped rather than rejected. Trap: distance 0 at the start, wrapped length addition and overlapping copies each need explicit handling.

```text
Problem: the pixel decoding loops call 'give me the next value in context ctx' once per sample. LZ77 copies have to fit behind that interface without changing the callers, and every decoded value must stay addressable for later copies. Corrupt streams must not cause out-of-bounds access.

State: lz77_window_ (kWindowSize = 1<<20 uint32, AlignedMemory deliberately not a std::vector to avoid zero-initialization cost), num_decoded_ (total values produced), num_to_copy_ (remaining length of the active copy) and copy_pos_ (source index). All indexing is & kWindowMask.

Per call: if num_to_copy_ > 0, take window[copy_pos_++], decrement, store it at window[num_decoded_++], and return it. No entropy decoding happens. Otherwise read a token. If it is a literal, store it in the window and return it. If it is a length token, compute num_to_copy_ and the distance. Then sanitize: if distance > num_decoded_, clamp to num_decoded_; if distance > kWindowSize, clamp to kWindowSize. Set copy_pos_ = num_decoded_ - distance. If distance is 0 (only possible when num_decoded_ is 0), memset the first min(num_to_copy_, window) entries to zero, which defines copying before the start as producing zeros. If num_to_copy_ < lz77_min_length_ after the addition, the 32-bit sum wrapped: zero the copy, MarkUnhealthy() and return 0, so the error surfaces at the reader's final check instead of producing phantom data. Then emit the first copied value immediately (the code inlines this to avoid recursive inlining).

Because source and destination advance one element at a time through the same buffer, overlapping copies (distance < length) naturally replicate a pattern: distance 1 is run-length encoding. Copying with memcpy would break that.

Supporting features: Save/Restore checkpoints snapshot state_, the counters and the next kMaxCheckpointInterval = 512 window slots, handling wrap-around with two memcpys. This allows speculative decoding to be rolled back. IsSingleValueAndAdvance skips decoding entirely when a context's ANS histogram has one symbol with full frequency and no raw bits. It refuses if a copy is pending or the symbol is an LZ77 escape, and still writes count values into the window so later distances stay valid.

Cost: one store per value, plus one load per copied value. 4 MiB of memory.

Reuse it wherever an LZ decoder must feed a pull-based consumer one element at a time. Clamping is acceptable when the format defines a deterministic result and a final integrity check (here the ANS final state and the bit-reader health) catches corruption.

Mistakes to avoid: using a non-power-of-two window. Bulk-copying overlapping ranges. Not recording copied values back into the window. Checking distance against the window size but not against the number of values decoded so far. Letting num_decoded_ - distance underflow. Forgetting that literals bypassing the window (for example a fast path) silently corrupt later distances.
```

### Two-dimensional special distance codes scaled by image width

`lib/jxl/dec_ans.h: kSpecialDistances, SpecialDistance`. LZ77 on raster data matches mostly at small (dx, dy) offsets, which are huge linear distances. 120 short codes map (dx, dy) to dx + dy*width, and plain distances shift up by 120. Trap: tiny widths make several codes collide; the encoder must keep the smallest code, and results below 1 clamp to 1.

```text
Problem: in a row-major stream, 'same as the pixel above' is distance = width, and 'above-left' is width+1. Those distances are large and differ per image, so a plain distance alphabet spreads probability thinly and needs many raw bits for the most useful matches.

The trick, taken from WebP lossless: a fixed table of 120 (dx, dy) pairs, kSpecialDistances, ordered roughly by expected frequency: (0,1), (1,0), (1,1), (-1,1), (0,2), (2,0), ... out to (8,7). SpecialDistance(i, multiplier) returns dx + multiplier*dy, clamped below at 1. The multiplier is the image (channel) width, which both sides know from context and which is never transmitted per match. In the code, table entry {a, b} contributes a + multiplier*b, so (0,1) is exactly one row up and (1,0) is distance 1, the previous value (RLE).

Decoding (ANSSymbolReader constructor and read path): if distance_multiplier != 0, special_distances_[i] is precomputed for all 120 codes and num_special_distances_ = 120. A decoded distance symbol d < 120 maps through the table; otherwise distance = d + 1 - 120. With a multiplier of 0 there are no special codes and distance = d + 1. Non-image streams therefore keep the cheaper plain mapping.

Encoding inverts the map. HashChain builds an unordered_map from distance to code, filled from i = 119 down to 0 so that when two codes yield the same distance (likely when width is below 8, since the dx values reach ±8) the smallest code wins. LZ77HashMap uses a dense vector of size multiplier*8 + 8 filled the same way, and falls back to num_special_distances_ + dist - 1 for distances without a code. ApplyLZ77_RLE simply emits symbol 1 for distance 1 when a multiplier exists, or 0 otherwise. Its DASSERTs confirm that table entry 1 is (1,0).

Cost: a 240-byte table and a 120-entry precomputation per reader. Encoder lookups are a hash or array probe.

Reuse it for any LZ-style coding of 2D (or strided) data: images, spreadsheets, fixed-record files. Pick the table order by measured frequency so small codes go to common offsets, which helps the entropy coder.

Mistakes to avoid: inverting the table in increasing order (the larger, costlier code wins on collisions). Forgetting the clamp to 1, since negative dx on row 0 or tiny widths can make dx + w*dy zero or negative. Using a different multiplier on encoder and decoder (here both derive it from image_widths for each stream). Applying the special codes to streams that are not row-major images, where they only waste 120 symbols.
```

### Cost-gated run-length detection using prefix sums of token costs

`lib/jxl/enc_lz77.cc: ApplyLZ77_RLE`. The cheapest LZ77 mode copies only the previous value. Per-symbol costs from preliminary histograms go into a prefix-sum array, so each run costs O(1) to price against a rough copy cost. Trap: the result is kept only if the total saving beats a per-symbol overhead threshold.

```text
Problem: deciding whether to replace a run by a (length, distance=1) pair needs the cost of the literals it replaces. Re-summing per run is quadratic on long runs, and enabling LZ77 has a fixed price (an extra context, a larger alphabet, header bits). The cheap mode should therefore turn itself off when it does not pay.

Steps. SymbolCostEstimator first builds a histogram per context from the unmodified tokens, using the default hybrid config, and stores -log2(p) per (context, token). Unseen symbols cost ANS_LOG_TAB_SIZE (the maximum), a single-symbol histogram costs 0, and under force_huffman costs are rounded up to whole bits. For each stream, sym_cost[i+1] = sym_cost[i] + Bits(ctx, tok) + nbits, so any range cost is one subtraction.

Scan: at position i > 0, count num_to_copy, the number of following values equal to in[i-1].value. Values are compared, not contexts, because the decoder copies values regardless of context. If the count is 0, emit the literal. Else cost = sym_cost[i+num] - sym_cost[i]. lz77_cost = CeilLog2Nonzero(lz77_len+1) + 1, where lz77_len = num - min_length (the comment notes the subtraction may wrap, which is harmless because the result is used only when num >= min_length). If the run is shorter than min_length or the copy is not cheaper, the literals are copied out unchanged. Otherwise emit a length token (is_lz77_length, value num - min_length, the context of the first replaced value) and a distance token in nonserialized_distance_context, then skip the run. Saved bits go into bit_decrease.

Gate: after all streams, return the LZ77 tokens only if bit_decrease > 0.2 * total_symbols + 16. Otherwise return an empty vector, which the caller reads as 'LZ77 disabled' (BuildAndEncodeHistograms sets lz77.enabled only on a non-empty result). The 0.2 bits per symbol is a rough charge for the larger alphabet diluting every context's statistics.

Cost: one pass for costs, one linear scan, and O(n) memory for the prefix sums.

Reuse prefix-summed costs whenever a parser evaluates many range replacements. Reuse the global accept/reject gate for any optional coding tool with a fixed overhead.

Mistakes to avoid: estimating costs with a model the final coder will not use (here the hybrid config at estimation time is the default, a known approximation). Comparing contexts as well as values, which misses legal copies. Treating 'cheaper than literals by a hair' as a win when header overhead is ignored. Forgetting that the run continues the previous value, so position 0 can never start a copy.
```

### Optimal LZ77 parse as a shortest path over prefix costs

`lib/jxl/enc_lz77.cc: ApplyLZ77_Optimal`. Greedy matching ignores how a match changes later choices. A DP over positions keeps the cheapest cost to encode each prefix, relaxing literal and every match length, and backtracks at the end. Costs come from a greedy pre-pass. Trap: long runs make it quadratic unless candidates are skipped.

```text
Problem: find the segmentation of each token stream into literals and (length, distance) copies with minimal estimated bits. Greedy longest-match is suboptimal because a slightly shorter match or a literal can enable a much better next match.

Bootstrapping the cost model. The real price of a length or distance token depends on how often copies are used, which is unknown before parsing. The function first runs greedy ApplyLZ77_LZ77<7,3,true>. If that finds no worthwhile saving, it returns empty: the optimal search is skipped when greedy already shows LZ77 does not help. Otherwise SymbolCostEstimator is built from the greedy output with num_contexts + 1 contexts (including the distance context), so LenCost(ctx, len) and DistCost(dist_symbol) reflect a realistic mix of copy statistics. Literal costs again come from a prefix-sum array.

DP. prefix_costs[k] holds the best cost of encoding the first k values plus how the last step was taken (len, dist_symbol+1 or 0 for a literal, ctx). For each i: insert i into the hash chain. Relax prefix_costs[i+1] with a literal. Then collect matches: FindMatches calls back with (len, dist_symbol), stored as dist_symbols[len] = the minimum symbol seen for that exact length. A suffix-minimum pass then makes dist_symbols[j] the cheapest symbol available for any length >= j, since a match of length L also provides every shorter length at the same distance. This assumes a smaller symbol is cheaper. For every j from min_length up, relax prefix_costs[i+j] with prefix_costs[i] + LenCost + DistCost. Backtracking from the end emits tokens in reverse (the distance token is pushed before the length token, so after std::reverse the length comes first), then the output is reversed.

Avoiding quadratic time. In a long run, each position offers about n match lengths. The code tracks rle_length: consecutive positions whose longest match has distance symbol 0, symbol 1 with a width multiplier, or extends to the same end with the same distance (for matches over 256). After 8 such positions it sets skip_lz77 to skip match searches for the rest of the match except the last 10 or so positions, while literal relaxation continues. HashChain also caps chain length by the template parameter (1, 3, 8, 256 for the kOptc* methods).

Cost: O(n * matches * lengths) in the worst case without the skip, O(n) prefix-cost memory, a greedy pre-pass, and two estimator builds.

Reuse it for any parse problem with additive costs: LZ parsing, text segmentation, choosing between block types. Use a cheaper parse to seed the cost model.

Mistakes to avoid: using a static cost model that does not know copies exist (lengths would look prohibitively expensive). Relaxing only the longest match. Forgetting that the token for a match carries the context of its first position. Skipping literal relaxation together with match search, which breaks reachability. Emitting length and distance in the wrong order after backtracking.
```

### Bounded ring-buffer hash buckets with required-length pruning

`lib/jxl/enc_lz77.cc: LZ77HashMap::FindMatch`. Fast LZ77 match finding: each hash bucket is a tiny fixed-size ring of recent positions. A candidate is extended only if it could beat the current best, checked by first comparing the one element that would need to match. Evicted special distances are probed directly. Trap: tie-breaking must prefer cheaper distance symbols.

```text
Problem: greedy LZ77 over hundreds of thousands of tokens needs a match finder with bounded work per position and predictable memory. On images, the most valuable matches (pixel above, previous pixel) must not be lost just because a bucket overflowed.

Structure. data_ holds the token values. A Murmur-style hash of kHashSize (3) consecutive values, masked to 14 bits, selects a HashBucket: std::array<uint32_t, kBucketSize> positions, a uint16 insertion index and a size. Insertion overwrites the oldest entry, with a branch-free wrap (idx + 1 - (idx+1 >= kBucketSize) * kBucketSize). Template sizes 1, 3, 7, 15 or 31 trade speed for ratio (the comment suggests 2^k - 1 for performance). GetHash returns 0 near the end of the data, and the caller skips positions with fewer than kHashSize values left.

Search. For each candidate in the bucket: dist = pos - candidate, skipped if over kWindowSize. The distance is converted to its symbol (dense special-distance table, else 120 + dist - 1). Required length: if nothing has been found yet it is min_len. Otherwise it is len when this candidate's symbol is smaller than the current best's, and len + 1 when it is not. A candidate must therefore strictly lengthen the match, or tie it with a cheaper distance. Before the full extension it compares only data_[candidate + req_len - 1] against data_[pos + req_len - 1]. Most losers differ there, so the common rejection costs a single comparison. MatchLength then extends to the true length. Hash collisions need no special treatment because matches are verified by comparing data.

Evicted special distances. If the bucket is full, entries older than its oldest stored position may have been evicted. Before the bucket scan, every precomputed special distance (24 for small buckets, else all 120) whose distance exceeds pos - oldest_pos (and is no larger than pos) is checked directly at pos - dist with the same required-length pruning, plus a check of the first element. Distances at or below max_safe_dist need no probe, because any matching position that close would still be in the bucket. This recovers 'row above' matches cheaply.

Decision (ApplyLZ77_LZ77): compare the prefix-summed literal cost with a fitted LenCost + DistCost table, plus a per-context penalty for adding a copy symbol to a low-entropy context. In the *t variants an unprofitable match does not simply advance by one when it spans more than kHashSize: its interior is emitted as literals and inserted into the map, skipping ahead. The final gate is 0.2 bits per symbol + 16, relaxed for already very cheap streams.

Cost: O(bucket size) comparisons per position, 2^14 buckets of memory, and no chains to follow.

Reuse it for fast LZ encoders over symbol arrays, where a fixed-size ring per bucket gives a hard bound on search time.

Mistakes to avoid: probing the required-length position without bounds-checking pos + req_len. Preferring the longest match only and ignoring distance-symbol cost. Forgetting to insert skipped positions inside an accepted match (Update). Treating a hash match as a data match without verifying.
```


## libjxl: contexts, clustering and the prefix-code fallback

### Merge cost as entropy increase in bits

`lib/jxl/enc_cluster.cc: HistogramDistance, HistogramEntropy, HistogramCondition`. To decide whether two context histograms should share one code, measure the bits lost by merging them: H(a+b) − H(a) − H(b), using total-count-weighted entropy. Cache each histogram's entropy. Trap: if a cached entropy is stale after the histogram changes, the distances are silently wrong.

```text
Problem: you have many symbol histograms, one per context, and want to know how much it costs to code two of them with one shared distribution. The useful measure is not a normalized divergence. It is the absolute number of extra bits that merging adds. For a histogram with counts c_i and total T, the code length in bits is sum(-c_i * log2(c_i / T)). If two histograms are coded with one shared table, the cost is that quantity for the summed counts, and the loss is the difference from coding them apart. The loss is never negative, and it grows with how often the contexts occur. That is the behaviour you want: rare contexts are cheap to merge and frequent, distinct ones are not.

How libjxl does it: HistogramEntropy computes sum(-count * log2(count * inv_total)) with Highway SIMD over lanes of int32 counts converted to float, using FastLog2f. The Entropy helper zeroes the term where count == total. That avoids a log of exactly 1 that the approximate log might not return as 0, and it makes a single-symbol histogram cost exactly 0. The result goes into a mutable `entropy` field on the Histogram, so the function takes a const reference and still caches. HistogramDistance returns 0 if either side is empty. Otherwise it computes the entropy of a+b lane by lane, loading zeros past the end of the shorter vector, and subtracts a.entropy and b.entropy. Count vectors are padded to a multiple of Histogram::kRounding so the loops never need a scalar tail. HistogramCondition trims trailing all-zero vectors and recomputes total_count, so later loops run only over the occupied prefix.

Invariants: counts.size() is a multiple of kRounding, total_count equals the sum of counts, and the cached entropy matches the current counts. FastClusterHistograms keeps the last one by calling HistogramEntropy right after every AddHistogram into a cluster.

Cost: O(alphabet / lanes) per distance, with no allocation. The merged histogram is never built; the sum is formed in registers.

When to reuse: clustering contexts for any entropy coder, grouping blocks for a shared Huffman table, or any agglomerative step where the objective is total code length. Shannon entropy ignores the cost of storing the table itself. Where that matters, libjxl's thorough pass uses a real population cost instead (ANSPopulationCost).

Mistakes to avoid: normalizing by the total, which turns it into a divergence and loses the frequency weighting; forgetting to refresh the cached entropy after a merge; reading past the end of the shorter histogram; and using a fast approximate log without forcing the count == total case to zero, which leaves single-symbol histograms with a small nonzero cost.
```

### Farthest-first seeding with a bit-cost stop threshold

`lib/jxl/enc_cluster.cc: FastClusterHistograms`. Pick cluster centers greedily: start with the heaviest histogram, then repeatedly take the one farthest from all chosen centers. Stop at the cluster limit or when the farthest is under 48 bits away, then assign the rest. Trap: assignment updates centers as it goes, so the result depends on input order.

```text
Problem: reduce N context histograms to at most K clusters quickly, in O(N*K) distance evaluations instead of the O(N^2) pairs that agglomerative merging needs. Also stop early when more clusters would not pay for themselves.

How it works: histogram_symbols is filled with the sentinel value max_histograms, meaning 'unassigned'. Empty histograms are assigned to cluster 0 at once and given a distance of 0, which takes them out of every later search. The first center is the histogram with the largest total_count. Each round copies the current farthest histogram into `out`, records its index, and sets its distance to 0. Then, in one pass, it updates dists[i] = min(dists[i], ClusterDistance(in[i], newest_center)) and tracks the maximum. Only the newest center needs to be compared, because dists[i] already holds the minimum over the older ones. If the maximum remaining distance is under kMinDistanceForDistinct = 48 bits, the loop stops even if the cluster budget is not used up. The threshold is in bits saved, so it is roughly the price of sending another histogram. Finally, each unassigned histogram goes to its nearest center, is added into it, and that center's entropy is recomputed straight away.

Invariants: dists[i] == 0 means i is a center or empty. Every center is a copy of a real input histogram at the moment it is chosen. histogram_symbols ends with no sentinel values left; JXL_ENSURE checks that a finite best distance was found.

Cost: one distance per (input, center) pair in seeding, and the same again in assignment. Memory is one float per input.

When to reuse: whenever you need a bounded number of representatives under an additive cost and want a deterministic, fast first pass. The output works well as the start for a more expensive refinement (libjxl's kBest pair merge). For kFastest, ClusterHistograms caps K at 4.

Mistakes: comparing against all centers every round, which makes it quadratic in K; using a relative threshold, when the stop rule should be in the same units as the cost; and not resetting the argmax correctly (the code resets largest_idx to 0 and relies on dists[0] being either valid or 0). Also be aware that sequential assignment into growing centers means later histograms see merged centers, not the original seeds. That is cheaper than a second k-means iteration, but it is not order-independent.
```

### Prefix-code floor on merge distance for singleton histograms

`lib/jxl/enc_cluster.cc: ClusterDistance, NumSymbols`. Shannon entropy says a single-symbol histogram merged with a nearly pure one costs almost nothing. With prefix codes, though, a single symbol costs 0 bits while any multi-symbol code costs at least 1 bit per symbol. So when prefix codes are forced, the merge cost is raised to at least the singleton side's count.

```text
Problem: entropy-based clustering assumes fractional code lengths, as ANS gives. A prefix code cannot spend less than one bit on a symbol unless the alphabet has exactly one symbol, and then it spends zero. Take a histogram that is all zeros (a singleton) and another that is mostly zeros with a few ones. Shannon distance says merging them is nearly free. Under Huffman coding, every zero from the singleton side goes from 0 bits to 1 bit. The clustering would then make a choice that inflates the stream.

How it works: ClusterDistance first computes the ordinary HistogramDistance. If prefix codes are not in use, either side is empty, or the merged histogram still has at most one distinct symbol, that value is returned as is. Otherwise it counts distinct nonzero symbols on each side with NumSymbols(a, nullptr). For each side that is a singleton, it adds that side's total_count to `single`, and it returns max(distance, single). NumSymbols(a, &b) counts symbols of the element-wise sum without building it, which handles different vector lengths.

The flag that gets passed is params.force_huffman, from ClusterHistograms into FastClusterHistograms. It is not the later use_prefix_code decision. So the correction applies only when prefix coding is known in advance; when BuildAndEncodeHistograms picks prefix codes on its own (few tokens, fastest clustering), clustering has already run without the correction.

Cost: one extra scan per distance, and only in prefix mode. The scans are scalar, so prefix-mode clustering is slower than the SIMD entropy path.

When to reuse: any clustering or merging decision whose target is a Huffman or other integer-length code. The general lesson is to put a lower bound from the real coder's constraints onto an idealized cost model, at exactly the boundary where the ideal model is most wrong (near-zero entropy). The same reasoning applies to the encoder's all_singleton check: if every context has entropy below 1e-5, it switches to prefix codes, which code singletons for free.

Mistakes: applying the floor even when the merged result is itself a singleton (then the merge really is free, and the code checks NumSymbols(a, &b) <= 1 first); adding the floor to the distance instead of taking the max; and forgetting that the decision to use prefix codes may be made after clustering, which leaves the correction unused.
```

### Incremental clustering against frozen earlier histograms

`lib/jxl/enc_cluster.cc: FastClusterHistograms (prev_histograms path), HistogramKLDivergence; lib/jxl/enc_ans.cc: HistogramFromSymbolInfo`. In streaming encoding, histograms already sent cannot change. New contexts are scored against them by KL divergence (extra bits from coding with a fixed table), and only new clusters absorb data. Trap: Huffman-coded old tables have no counts; rebuild pseudo-counts 2^(15−depth) from code lengths.

```text
Problem: when an encoder emits histograms in several batches (libjxl streaming mode, DC groups), later contexts may reuse earlier clusters, but those clusters are already in the bitstream and frozen. Merging into them must not change them, and the cost of reusing one differs from the cost of merging two mutable clusters.

How it works: BuildAndStoreEntropyCodes turns each stored encoding_info back into a Histogram with HistogramFromSymbolInfo. For ANS it uses the normalized frequencies. For prefix codes, which keep only depths, it uses count = 1 << (PREFIX_MAX_BITS - depth), the implied probability 2^-depth scaled to integers. These are passed in as the first prev_histograms entries of `out`. FastClusterHistograms computes their entropies, then sets each input's initial distance to the minimum HistogramKLDivergence(in[i], old_j). That function returns the cross-entropy of coding `actual` with `coding`'s probabilities minus actual's own entropy: the exact extra bits of using a fixed table. A symbol present in actual but missing from coding gives -infinity in the log lane, so the cost is infinite. An empty coding histogram returns infinity at once. The first new seed is the input farthest from every old table, not the heaviest. In the final assignment, old clusters are scored with KL and new ones with ClusterDistance. A histogram assigned to an old cluster is not added into it (`if (best >= prev_histograms) AddHistogram`). HistogramReindex keeps the old indices fixed and numbers the new ones after them. The kBest refinement runs only when prev_histograms == 0.

Invariants: the old tables are never changed; symbols missing from an old table make it unusable (infinite cost), not merely expensive.

Cost: K_old extra KL evaluations per input; otherwise the same as the plain fast clustering.

When to reuse: incremental or streaming compressors, dictionary-style table reuse, adaptive schemes that choose between 'reuse table k' and 'send a new table'. The asymmetric KL is the right measure when one side is fixed. The symmetric merge cost is right when both sides will be pooled.

Mistakes: using the symmetric merge distance against frozen tables (it assumes the old table would move toward the new data); allowing a zero-probability symbol to give a finite cost, which leads to an unencodable stream; and rebuilding counts from Huffman depths without the 2^-depth scaling.
```

### Greedy pair merging with a lazy-invalidated priority queue

`lib/jxl/enc_cluster.cc: ClusterHistograms (kBest branch, HistogramPair)`. Refine clusters by repeatedly merging the pair with the most negative real coding cost. A heap keeps candidate pairs, and a version number on each cluster lets stale entries be discarded when popped instead of being removed. Trap: the validity rule must reject pairs whose member changed or died.

```text
Problem: after fast clustering, some clusters may still be cheaper together once the real cost of storing each histogram is counted. Shannon entropy ignores that cost. You want best-first agglomeration, but a priority queue cannot update or delete entries efficiently.

How it works: each surviving cluster's `entropy` is replaced by ANSPopulationCost(), which counts header and data bits for a real normalized ANS histogram. Every cluster starts with version 1, and next_version starts at 2. For every pair i<j, the code builds the merged histogram, computes cost = cost(merged) - cost(i) - cost(j), and pushes only pairs with cost < 0, because the others never help. Each entry stores max(version[i], version[j]). operator< compares tuples with '>' so that std::priority_queue, a max-heap, pops the lowest cost first. The full tuple (cost, first, second, version) gives a deterministic tie-break. When a pair is popped, it is discarded unless its stored version equals the current max(version[first], version[second]) and neither version is 0. A valid pair merges second into first, recomputes first's cost, rewrites `renumbering` entries that pointed at second, sets version[second] = 0 (dead) and version[first] = next_version++, then pushes new beneficial pairs between first and every live cluster. At the end, live clusters are packed together and histogram_symbols is mapped through renumbering and then reverse_renumbering.

Why the version check is sound: the new version is larger than every version issued before. So any old entry involving first now has a different max and fails. Entries involving second fail because second is 0. Entries between untouched clusters stay valid.

Cost: O(K^2) population-cost evaluations at the start and O(K) per merge. The heap can hold O(K^2) entries. `renumbering` has one entry per cluster from the fast pass, so rewriting it is O(K) per merge; the N input symbols are remapped through it only once, at the end. This is affordable because K is at most 128 after the fast pass, and the branch runs only for kBest and only without frozen histograms.

When to reuse: any best-first agglomeration (Huffman-like merges, region merging, hierarchical clustering) whose merge costs change after each merge. Lazy deletion with versions is much simpler than an indexed heap.

Mistakes: storing only one side's version (then a change to the other side goes unnoticed); reusing version numbers; enqueueing non-improving pairs (heap growth for nothing); forgetting to remap inputs that pointed at a merged cluster; and nondeterministic tie-breaking, which makes encoder output vary between runs.
```

### Canonical context-map renumbering and a hard cluster cap

`lib/jxl/enc_cluster.cc: HistogramReindex, ClusterHistograms; lib/jxl/enc_context_map.h: kClustersLimit`. After clustering, renumber clusters in order of first use in the context map and drop the unused ones. That makes the map canonical, keeps it gap-free (the decoder requires this), and helps move-to-front. The cluster count is capped at 128, well under the uint8 limit. Trap: renumber only the new clusters.

```text
Problem: clustering returns arbitrary cluster ids, sometimes with gaps where a cluster ended up unused or a merge emptied it. The bitstream stores the context map as bytes, and the decoder computes the number of histograms as max(id)+1 and rejects maps that skip an id. Arbitrary numbering also hurts the context map's own compression.

How it works: HistogramReindex copies `out`, maps each frozen previous index i to itself, then scans the symbols in context order. The first time an unseen id appears, it gets the next free index and its histogram is copied into that slot. `out` is shrunk to the number of indices used, and every symbol is rewritten through the map. The result: new cluster ids appear in increasing order of first use (the first new context uses prev_histograms, the next new one prev_histograms+1, and so on), and no unused histogram stays in `out`. A std::map is used for lookup; with at most 256 ids, that is cheap.

The cap: ClusterHistograms takes max_histograms = min(caller limit, params.max_histograms, in.size()), and 4 for kFastest. The caller passes kClustersLimit = 128. Faster-decoding settings lower params.max_histograms (6 for AC when decoding_speed_tier >= 1, 12 for modular when it is >= 2), because fewer tables mean better cache behaviour in the decoder. In streaming mode, enc_frame.cc gives each group a share of what remains of the 128-histogram budget (a quarter of it, or at most 4 when fewer than 20 remain). On the decoder side, kMaxClusters = 256 is enforced because entries are uint8_t.

Invariants: ids are dense in [0, out.size()); every id is used; frozen ids are unchanged.

Cost: one pass over the map plus a copy of the histograms.

When to reuse: any place where a label array is serialized, such as palette indices, cluster assignments or segment ids. Canonical first-use order makes the output deterministic, lets the decoder check completeness, and gives move-to-front or delta coding small numbers.

Mistakes: renumbering frozen ids that are already in the stream; keeping empty clusters (the decoder's completeness check fails); letting the cap drift above the storage width of the map entries; and applying the cap after clustering instead of passing it into the clustering, which wastes the best merges.
```

### Context map coding: pick the cheapest of three encodings

`lib/jxl/enc_context_map.cc: EncodeContextMap, MoveToFrontTransform; lib/jxl/dec_context_map.cc: DecodeContextMap, VerifyContextMap`. The context map is coded by the same entropy coder it configures. The encoder measures three options in dry runs (fixed-width, entropy-coded raw, entropy-coded after move-to-front) and writes the cheapest. Trap: the recursion must end, so the decoder forbids LZ77 for tiny maps and checks the map.

```text
Problem: the context-to-cluster map can have hundreds of entries. Its best encoding depends on its structure: constant, a few clusters spread at random, or long repeated runs. No single method wins every time.

How the encoder does it: with one histogram, it writes 1 (simple), then 2 bits of 0, meaning zero bits per entry. Otherwise it builds two token streams, one of the raw ids and one of their move-to-front indices. The MTF alphabet is the identity list over [0, max_value]. Each id outputs its position in the list and moves to the front, so repeats become 0 and recently used ids become small numbers. Both streams go through BuildAndEncodeHistograms with writer = nullptr. In that mode the full pipeline runs (LZ77, uint config, histogram cost) but only returns a bit count. Then the fixed-width cost entry_bits * size is computed, where entry_bits = ceil(log2(num_histograms)). It is eligible only if entry_bits < 4, because the field holding it is 2 bits wide. The winner is then written: either '1, entry_bits, entries', or '0, use_mtf bit, histograms, tokens'. The map's own entropy code has a single context, so the recursion stops after one level (the builder.size() == 1 path writes no nested map). uint_method kContextMap chooses a hybrid-uint config suited to small ids.

How the decoder protects itself: it reads the same flags. In the entropy-coded case, it calls DecodeHistograms with disallow_lz77 = (size <= 2), so a malicious stream cannot chain nested maps without end and overflow the stack. It rejects ids >= 256, checks the final ANS state, and applies InverseMoveToFrontTransform (a 256-entry identity table; the shift is done with SIMD loads and stores into a buffer padded by 64 bytes, and skipped for index 0). VerifyContextMap requires every entry < num_htrees and every id in [0, num_htrees) to appear.

Cost: the map is entropy-coded up to three times (two dry runs, one real). That is cheap because the map is small.

When to reuse: side information that is small but varied, such as palettes, label maps or tree descriptions. Using measured cost on the real coder instead of a heuristic is robust, and it reuses code you already have.

Mistakes: making the dry run and the real write differ (different params give a wrong comparison); ignoring the width of the header field when offering the fixed-width mode; having no recursion bound in the decoder; skipping the completeness check, which lets an attacker declare tables that are never filled in; and using different initial MTF tables in encoder and decoder (here both are identity, so a shorter encoder table is still consistent).
```

### Length-limited Huffman by flooring counts and retrying

`lib/jxl/enc_huffman_tree.cc: CreateHuffmanTree`. Build a Huffman tree with a two-queue merge over sorted leaves, with sentinels standing in for bounds checks. If the deepest code exceeds the limit, raise every nonzero count to at least count_limit−1, doubling the limit each time, and rebuild. Trap: zero-count depths are never written, so callers must zero them first.

```text
Problem: the format caps code lengths (15 for symbol codes, 5 for the code-length code here). Plain Huffman can go deeper on skewed data. Optimal length-limited methods (package-merge, Katajainen) are more complex. The comments say flooring is good enough for the block sizes used, where a second pass almost never happens.

How it works: for count_limit = 1, 2, 4, ..., it builds leaves for nonzero symbols with count max(data[i], count_limit - 1), iterating from high index to low. With exactly one leaf, depth = 1 is set as a placeholder for the caller to fix, and the function returns. Otherwise the leaves are sorted ascending by count, with ties broken by higher symbol index first, which makes the output deterministic. Two sentinel nodes with count UINT32_MAX are appended. Index i walks the sorted leaves; j starts at n+1 and walks the internal nodes. Internal nodes are created in non-decreasing order, so they form a second sorted queue and no heap is needed. Each step picks the smaller head twice. The trailing sentinel slot is overwritten with the new parent and a fresh sentinel is pushed, so a sentinel always ends both queues and the comparisons never run past the data. After n-1 merges the root is at 2n-1. SetDepth recurses to assign leaf depths. If the maximum depth is within tree_limit, it is done. Otherwise the loop repeats with a doubled floor, which flattens the distribution until the tree fits.

Invariants: the leaves are sorted, the internal nodes come out in sorted order, and there are always sentinels at index n and at the end. Node indices are int16, so the alphabet must stay well below 32768 entries.

Cost: O(n log n) for the sort per attempt, and the number of attempts is logarithmic in the dynamic range of the counts. Depth computation is recursive, with depth bounded by n.

When to reuse: any encoder that needs a deterministic length-limited prefix code where a slight loss of optimality is fine. The two-queue merge is worth using even without a limit, since it replaces a heap.

Mistakes: assuming every depth entry is written, when entries for zero-count symbols are left alone and the caller must zero the array (enc_ans.cc allocates zeroed vectors); not handling the one-symbol case, where Huffman gives depth 0 and the format needs special treatment (BuildAndStoreHuffmanTree writes a dedicated 1-symbol simple code); nondeterministic tie-breaking; and flooring with count_limit itself rather than count_limit-1, which changes the first iteration, where the floor must be 0.
```

### Bit-reversed canonical codes and a two-level lookup table

`lib/jxl/enc_huffman_tree.cc: ConvertBitDepthsToSymbols; lib/jxl/huffman_table.cc: BuildHuffmanTable, GetNextKey; lib/jxl/dec_huffman.cc: ReadFromBitStream`. Only code lengths are sent; both sides derive canonical codes from them. The bit writer is LSB-first, so codes are stored bit-reversed and the decoder indexes an 8-bit root table directly with peeked bits, using second-level tables for longer codes. Trap: reject incomplete code lengths before building the table.

```text
Problem: transmitting full codewords wastes bits, and decoding bit by bit is slow. With canonical Huffman, lengths alone determine the codes. With an LSB-first bit reader, the decoder can peek k low bits and index a table, provided the first code bit sits in the lowest position.

Encoder: ConvertBitDepthsToSymbols counts the lengths (bl_count, with length 0 forced to 0), computes next_code[len] = (next_code[len-1] + bl_count[len-1]) << 1 as in DEFLATE, and gives each used symbol, in symbol order, next_code[depth]++ bit-reversed to `depth` bits. ReverseBits uses a 4-bit reversal table, builds the result one nibble at a time, and shifts right by (-num_bits & 3) to drop the overshoot. WriteTokens then writes depth bits and the extra bits in one call: data = code | (extra << depth).

Decoder: BuildHuffmanTable sorts symbols by (length, symbol) using offset counts. If only one symbol is present, every entry is set to {bits 0, value}, so decoding it consumes no bits. Otherwise the root table is filled for lengths up to min(root_bits, max_length). Each code of length L is written to every 2^L-th entry with ReplicateValue, because the high bits are don't-care. GetNextKey increments the key in bit-reversed order (find the highest set bit run, clear it, set the next). If max_length < root_bits, a smaller table is built and doubled with memcpy. Longer codes go to second-level tables. NextTableBitSize finds the smallest width that holds all codes sharing this root prefix by walking the remaining counts. The root entry stores bits = root_bits + sub_bits and value = an offset to the sub-table. kHuffmanTableBits is 8, and the caller reserves alphabet_size + 376 entries.

Completeness: ReadFromBitStream requires the code-length-code lengths to use the Kraft space of 32 exactly (unless only one code is present). ReadHuffmanCodeLengths requires the space of 32768 to reach exactly 0. A complete code means the table has no holes, so the decoder never hits an uninitialized entry. Codes with 4 or fewer symbols use a 'simple code': ids are sent with ceil(log2(alphabet)) bits, plus a tree-select bit for 4 symbols, and the decoder sorts them so encoder and decoder agree.

Cost: table building is linear in the table size. Decoding is one peek and one lookup, or two for long codes.

When to reuse: any LSB-first prefix decoder (DEFLATE and Brotli are built the same way).

Mistakes: emitting MSB-first canonical codes into an LSB-first writer; forgetting the zero-length case for one symbol; skipping the Kraft check (an over-subscribed code overflows the table, an incomplete one leaves holes); and sizing second-level tables from the longest code overall instead of the codes under that prefix.
```

### Prefix codes as a drop-in alternative to ANS

`lib/jxl/enc_ans.cc: BuildAndEncodeHistograms (use_prefix_code), BuildAndStoreANSEncodingData, WriteTokens; lib/jxl/dec_ans.h: ReadSymbolWithoutRefill`. The encoder chooses one bit per stream: prefix codes for tiny streams, fastest effort or all-singleton contexts, and ANS otherwise. Context map, clustering, hybrid-uint tokens and LZ77 are shared; only the per-symbol tables and the token writer differ. Trap: ANS writes backward with a 32-bit state, while prefix codes write forward.

```text
Problem: ANS compresses better but costs a 32-bit final state, larger histogram headers, and a reversed encoding pass. Prefix codes decode quickly and cost nothing for single-symbol contexts. You want both without two separate entropy pipelines.

The decision (only when params.initialize_global_state; later streaming batches keep the earlier choice): use_prefix_code = force_huffman || total_tokens < 100 || clustering == kFastest || fuzzer mode. Otherwise, if every context histogram has Shannon entropy below 1e-5 (all singletons), prefix codes are used as well, because they code those symbols in zero bits while ANS still pays for its state.

What is shared: EntropyEncodingData keeps one context_map, one uint_config per cluster, the LZ77 parameters, and encoding_info as a per-cluster vector of ANSEncSymbolInfo. That struct holds either freq/ANS fields or depth/bits. Clustering, EncodeContextMap and ChooseUintConfigs run the same way in both modes. What differs: LZ77 length symbols start at min_symbol 512 for forced Huffman and 224 otherwise. log_alpha_size is PREFIX_MAX_BITS for prefix codes; for ANS it is sent as 2 bits (log_alpha_size − 5). Prefix mode also sends each cluster's alphabet size with StoreVarLenUint16. BuildAndStoreANSEncodingData branches: in prefix mode it builds and stores a Huffman tree, either into the real writer or into a temporary writer when only a cost estimate is wanted. It returns header bits plus sum(count × depth). Histograms with alphabet ≤ 1 cost 0.

Writing: prefix mode walks the tokens forward and writes code and extra bits in one call. ANS mode walks backward, collects bits into 64-bit chunks in reversed order, writes the 32-bit state first, and then writes the chunks back to front, so the decoder reads forward. The decoder keeps a use_prefix_code_ flag and branches per symbol in ReadSymbolWithoutRefill (marked JXL_UNLIKELY). It also has specialized paths, such as IsHuffRleOnly, for prefix-code streams that contain only LZ77 runs.

Cost: one flag bit. Estimating costs in prefix mode really writes a tree into a scratch buffer.

When to reuse: codecs that want a fast mode and a strong mode in one format. Keep modelling (contexts, clustering, tokenization) separate from the final coder, so that switching coders changes only the table builder and the token writer.

Mistakes: letting clustering assume ANS-style fractional costs when prefix codes will be used (ClusterDistance corrects this only under force_huffman, and kBest still scores with ANS population cost); forgetting the dry-run path's separate size writer, which makes the estimate differ from the real write; and changing the mode partway through a streaming session, after tables have already been emitted.
```

