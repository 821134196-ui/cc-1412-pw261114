# Sharded optimizer-state handoff experiment report

## scale_out_2to4 — p2p
_grow membership 2 -> 4 ranks; every momentum/step pair migrates_

### Correctness (vs single-process reference)
- trained parameters bit-exact vs reference: **True**
- data cursor: 96/96 samples, duplicates=0, gaps=0, ok=**True**
- manifest invariants + checkpoint cross-check: **True**
- update-sequence numbers all = 8: **True**
- exclusive parameter ownership every epoch: **True**
- batch/shard overlap observed: **True** (4 ranks with commits after batch-read)

### Peak memory (deterministic ledger)
- max per-rank peak: **41.20 MiB** (rank 0, at `rx-buffer:weights_install`)
  - rank 0: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 1: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 2: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 3: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 4: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 5: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
- sum of per-rank peaks: 238.07 MiB
- **handoff-window peak** (state-transfer footprint, the metric that separates the two strategies): **33.57 MiB** (rank 3, `rx-buffer:shard`)
- **cumulative optimizer-state bytes materialized** (scheduling-independent): total **9.16 MiB**, max per rank 3.05 MiB (rank 2)

### Transport
- sent 845513216 B / delivered 845513216 B (316 / 316 msgs); dropped=0, dead-dst purged=0, stale rejected=0
- in-flight byte high-water mark: 58.01 MiB
  - epoch 1: retries=42, recovered-from-checkpoint=0, crashed=[], dropped=0, stale-rejected=0

## scale_out_2to4 — full-copy
_grow membership 2 -> 4 ranks; every momentum/step pair migrates_

### Correctness (vs single-process reference)
- trained parameters bit-exact vs reference: **True**
- data cursor: 96/96 samples, duplicates=0, gaps=0, ok=**True**
- manifest invariants + checkpoint cross-check: **True**
- update-sequence numbers all = 8: **True**
- exclusive parameter ownership every epoch: **True**
- batch/shard overlap observed: **True** (4 ranks with commits after batch-read)

### Peak memory (deterministic ledger)
- max per-rank peak: **42.73 MiB** (rank 2, at `tx-buffer:grads`)
  - rank 0: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 1: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 2: peak 42.73 MiB (`tx-buffer:grads`), end 12.21 MiB
  - rank 3: peak 42.73 MiB (`tx-buffer:grads`), end 12.21 MiB
  - rank 4: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 5: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
- sum of per-rank peaks: 244.18 MiB
- **handoff-window peak** (state-transfer footprint, the metric that separates the two strategies): **36.63 MiB** (rank 3, `full-copy-receipt-foreign`)
- **cumulative optimizer-state bytes materialized** (scheduling-independent): total **36.62 MiB**, max per rank 9.16 MiB (rank 2)

### Transport
- sent 874325120 B / delivered 874325120 B (358 / 358 msgs); dropped=0, dead-dst purged=0, stale rejected=0
- in-flight byte high-water mark: 64.11 MiB
  - epoch 1: retries=42, recovered-from-checkpoint=0, crashed=[], dropped=0, stale-rejected=0

## scale_in_4to2 — p2p
_shrink 4 -> 2 ranks then 2 -> 2 with fresh rank ids_

### Correctness (vs single-process reference)
- trained parameters bit-exact vs reference: **True**
- data cursor: 88/88 samples, duplicates=0, gaps=0, ok=**True**
- manifest invariants + checkpoint cross-check: **True**
- update-sequence numbers all = 8: **True**
- exclusive parameter ownership every epoch: **True**
- batch/shard overlap observed: **False** (0 ranks with commits after batch-read)

### Peak memory (deterministic ledger)
- max per-rank peak: **41.20 MiB** (rank 4, at `rx-buffer:weights_install`)
  - rank 0: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 1: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 2: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 3: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 4: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 5: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 6: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 7: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
- sum of per-rank peaks: 320.48 MiB
- **handoff-window peak** (state-transfer footprint, the metric that separates the two strategies): **15.26 MiB** (rank 4, `rx-buffer:shard`)
- **cumulative optimizer-state bytes materialized** (scheduling-independent): total **18.31 MiB**, max per rank 4.58 MiB (rank 4)

### Transport
- sent 771848896 B / delivered 771848896 B (234 / 234 msgs); dropped=0, dead-dst purged=0, stale rejected=0
- in-flight byte high-water mark: 36.64 MiB
  - epoch 1: retries=12, recovered-from-checkpoint=0, crashed=[], dropped=0, stale-rejected=0
  - epoch 2: retries=0, recovered-from-checkpoint=0, crashed=[], dropped=0, stale-rejected=0

## scale_in_4to2 — full-copy
_shrink 4 -> 2 ranks then 2 -> 2 with fresh rank ids_

### Correctness (vs single-process reference)
- trained parameters bit-exact vs reference: **True**
- data cursor: 88/88 samples, duplicates=0, gaps=0, ok=**True**
- manifest invariants + checkpoint cross-check: **True**
- update-sequence numbers all = 8: **True**
- exclusive parameter ownership every epoch: **True**
- batch/shard overlap observed: **False** (0 ranks with commits after batch-read)

### Peak memory (deterministic ledger)
- max per-rank peak: **41.20 MiB** (rank 4, at `rx-buffer:weights_install`)
  - rank 0: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 1: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 2: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 3: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 4: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 5: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 6: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 7: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
- sum of per-rank peaks: 320.48 MiB
- **handoff-window peak** (state-transfer footprint, the metric that separates the two strategies): **18.32 MiB** (rank 6, `rx-buffer:shard`)
- **cumulative optimizer-state bytes materialized** (scheduling-independent): total **36.62 MiB**, max per rank 9.16 MiB (rank 4)

### Transport
- sent 791056832 B / delivered 791056832 B (262 / 262 msgs); dropped=0, dead-dst purged=0, stale rejected=0
- in-flight byte high-water mark: 36.64 MiB
  - epoch 1: retries=12, recovered-from-checkpoint=0, crashed=[], dropped=0, stale-rejected=0
  - epoch 2: retries=0, recovered-from-checkpoint=0, crashed=[], dropped=0, stale-rejected=0

## faulty_2to4 — p2p — failure: {'drop_one_shard': True, 'drop_param': 'w0.0', 'crash_senders_after_ckpt': [], 'crash_receiver': None, 'crash_receiver_after_acks': 1}
_scale-out with injected handoff failures_

### Correctness (vs single-process reference)
- trained parameters bit-exact vs reference: **True**
- data cursor: 96/96 samples, duplicates=0, gaps=0, ok=**True**
- manifest invariants + checkpoint cross-check: **True**
- update-sequence numbers all = 8: **True**
- exclusive parameter ownership every epoch: **True**
- batch/shard overlap observed: **True** (4 ranks with commits after batch-read)

### Peak memory (deterministic ledger)
- max per-rank peak: **42.73 MiB** (rank 2, at `tx-buffer:shard_ack`)
  - rank 0: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 1: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 2: peak 42.73 MiB (`tx-buffer:shard_ack`), end 12.21 MiB
  - rank 3: peak 39.68 MiB (`tx-buffer:shard_ack`), end 12.21 MiB
  - rank 4: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 5: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
- sum of per-rank peaks: 241.13 MiB
- **handoff-window peak** (state-transfer footprint, the metric that separates the two strategies): **35.10 MiB** (rank 2, `rx-buffer:shard`)
- **cumulative optimizer-state bytes materialized** (scheduling-independent): total **9.16 MiB**, max per rank 3.05 MiB (rank 2)

### Transport
- sent 850322528 B / delivered 848722272 B (330 / 329 msgs); dropped=1, dead-dst purged=0, stale rejected=0
- in-flight byte high-water mark: 62.59 MiB
  - epoch 1: retries=50, recovered-from-checkpoint=0, crashed=[], dropped=1, stale-rejected=0

## faulty_2to4 — p2p — failure: {'drop_one_shard': False, 'drop_param': None, 'crash_senders_after_ckpt': [0], 'crash_receiver': None, 'crash_receiver_after_acks': 1}
_scale-out with injected handoff failures_

### Correctness (vs single-process reference)
- trained parameters bit-exact vs reference: **True**
- data cursor: 96/96 samples, duplicates=0, gaps=0, ok=**True**
- manifest invariants + checkpoint cross-check: **True**
- update-sequence numbers all = 8: **True**
- exclusive parameter ownership every epoch: **True**
- batch/shard overlap observed: **True** (4 ranks with commits after batch-read)

### Peak memory (deterministic ledger)
- max per-rank peak: **41.20 MiB** (rank 0, at `rx-buffer:weights_install`)
  - rank 0: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 1: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 2: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 3: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 4: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 5: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
- sum of per-rank peaks: 238.07 MiB
- **handoff-window peak** (state-transfer footprint, the metric that separates the two strategies): **33.57 MiB** (rank 3, `rx-buffer:shard`)
- **cumulative optimizer-state bytes materialized** (scheduling-independent): total **9.16 MiB**, max per rank 3.05 MiB (rank 2)

### Transport
- sent 839078656 B / delivered 834276672 B (273 / 266 msgs); dropped=0, dead-dst purged=0, stale rejected=0
- in-flight byte high-water mark: 48.85 MiB
  - epoch 1: retries=38, recovered-from-checkpoint=25, crashed=[0], dropped=0, stale-rejected=0

## faulty_2to4 — p2p — failure: {'drop_one_shard': False, 'drop_param': None, 'crash_senders_after_ckpt': [], 'crash_receiver': 2, 'crash_receiver_after_acks': 2}
_scale-out with injected handoff failures_

### Correctness (vs single-process reference)
- trained parameters bit-exact vs reference: **True**
- data cursor: 96/96 samples, duplicates=0, gaps=0, ok=**True**
- manifest invariants + checkpoint cross-check: **True**
- update-sequence numbers all = 8: **True**
- exclusive parameter ownership every epoch: **True**
- batch/shard overlap observed: **False** (0 ranks with commits after batch-read)

### Peak memory (deterministic ledger)
- max per-rank peak: **41.20 MiB** (rank 0, at `rx-buffer:weights_install`)
  - rank 0: peak 41.20 MiB (`rx-buffer:weights_install`), end 16.79 MiB
  - rank 1: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 2: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 3: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 4: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
  - rank 5: peak 38.15 MiB (`rx-buffer:weights_install`), end 10.68 MiB
- sum of per-rank peaks: 238.07 MiB
- **handoff-window peak** (state-transfer footprint, the metric that separates the two strategies): **25.95 MiB** (rank 0, `rx-buffer:shard_req`)
- **cumulative optimizer-state bytes materialized** (scheduling-independent): total **9.16 MiB**, max per rank 3.05 MiB (rank 2)

### Transport
- sent 853492416 B / delivered 840687936 B (287 / 271 msgs); dropped=0, dead-dst purged=0, stale rejected=0
- in-flight byte high-water mark: 36.64 MiB
  - epoch 1: retries=49, recovered-from-checkpoint=0, crashed=[2], dropped=0, stale-rejected=0

## faulty_2to4 — full-copy — failure: {'drop_one_shard': True, 'drop_param': 'w0.0', 'crash_senders_after_ckpt': [], 'crash_receiver': None, 'crash_receiver_after_acks': 1}
_scale-out with injected handoff failures_

### Correctness (vs single-process reference)
- trained parameters bit-exact vs reference: **True**
- data cursor: 96/96 samples, duplicates=0, gaps=0, ok=**True**
- manifest invariants + checkpoint cross-check: **True**
- update-sequence numbers all = 8: **True**
- exclusive parameter ownership every epoch: **True**
- batch/shard overlap observed: **True** (4 ranks with commits after batch-read)

### Peak memory (deterministic ledger)
- max per-rank peak: **42.73 MiB** (rank 4, at `tx-buffer:grads`)
  - rank 0: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 1: peak 41.20 MiB (`rx-buffer:weights_install`), end 13.73 MiB
  - rank 2: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 3: peak 39.68 MiB (`rx-buffer:weights_install`), end 12.21 MiB
  - rank 4: peak 42.73 MiB (`tx-buffer:grads`), end 10.68 MiB
  - rank 5: peak 42.73 MiB (`tx-buffer:grads`), end 10.68 MiB
- sum of per-rank peaks: 247.23 MiB
- **handoff-window peak** (state-transfer footprint, the metric that separates the two strategies): **36.63 MiB** (rank 4, `full-copy-receipt-foreign`)
- **cumulative optimizer-state bytes materialized** (scheduling-independent): total **36.62 MiB**, max per rank 9.16 MiB (rank 2)

### Transport
- sent 869505120 B / delivered 867904864 B (330 / 329 msgs); dropped=1, dead-dst purged=0, stale rejected=0
- in-flight byte high-water mark: 58.01 MiB
  - epoch 1: retries=43, recovered-from-checkpoint=0, crashed=[], dropped=1, stale-rejected=0

### OS RSS cross-check (each strategy in a fresh subprocess)
| scenario | strategy | subprocess peak RSS (MiB) | ledger handoff peak (MiB) | ledger overall peak (MiB) |
|---|---|---|---|---|
| scale_out_2to4 | p2p | 2182.94 | 33.57 | 41.20 |
| scale_out_2to4 | full-copy | 2182.94 | 38.16 | 44.26 |

### Strategy comparison: full-copy vs P2P
| scenario | strategy | cumulative state materialized (MiB) | handoff-window peak (MiB) | overall per-rank peak (MiB) | correct |
|---|---|---|---|---|---|
| scale_out_2to4 | full-copy | 36.62 | 36.63 | 42.73 | True |
| scale_out_2to4 | p2p | 9.16 | 33.57 | 41.20 | True |
| scale_in_4to2 | full-copy | 36.62 | 18.32 | 41.20 | True |
| scale_in_4to2 | p2p | 18.31 | 15.26 | 41.20 | True |
| faulty_2to4 | full-copy | 36.62 | 36.63 | 42.73 | True |
| faulty_2to4 | p2p | 9.16 | 35.10 | 42.73 | True |
| faulty_2to4 | p2p | 9.16 | 33.57 | 41.20 | True |
| faulty_2to4 | p2p | 9.16 | 25.95 | 41.20 | True |
