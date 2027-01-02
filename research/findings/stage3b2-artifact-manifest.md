# Stage 3B.2 / 3B.3A — artifact and verification manifest

Recorded 2027-01-02. Original run: [52951976274](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274). Original experiment commit: `4b867f4a6aac1fbceea3137e3b208653a2b0166e`. Protocol commit: `55c9dde578fa17aa58628d7c9401c550c273ce36`. Standalone verifier and analysis source pinned to `6ae66f142721ebc7a40e3ddd234678e80acedea4`.

## Original artifacts

All archive SHA-256 digests match the original GitHub metadata. Expiration reported by GitHub: 2027-03-31, approximately 10:56 UTC. The researcher retained all five original ZIP byte streams in a separate private archive prior to expiration (FNO_Stage3B3A_Verified_Archive.zip, 7,575,545 bytes), not a repack of their internal files. The private archive is intentionally not published as part of this commit.

| Artifact | ID | Original ZIP SHA-256 |
|---|---|---|
| stage3b2-id | [18325725396](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274/artifacts/18325725396) | `7a09d3f323a084dd78f2e039066c1e38ef5e1b89f5e8557f45eeeb6c0f5f2585` |
| stage3b2-mild | [18324797239](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274/artifacts/18324797239) | `cfe85c163fae5812e328ed9b1ae24e512b481ff31dcc2e64a4b3414a09815bef` |
| stage3b2-strong | [18324078401](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274/artifacts/18324078401) | `290d3de3238534c6f79eb321ea70ed404bfebd2506adc270f15420cf6163cbab` |
| stage3b2-tests | [18324337494](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274/artifacts/18324337494) | `c8d3a7a93af5d2798a24e5c9361752958702065421a466f81c69e4d9cd206f7b` |
| stage3b2-combined | [18324308840](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274/artifacts/18324308840) | `cffc973a988415e14370a30a0cef2a261d546e58189176df6f962279d3075d1f` |

Private bundle SHA-256: `d54ca7d10bb5c3ecce77c6d037b9a3c3cb1bb4df1407cddc37ad3d9edeeb0db7`.

## Verified generated outputs

The following are the existing files from the 2027-01-01 completed standalone audit and refinement, with no new run in this documentation update.

| File | Bytes | SHA-256 |
|---|---:|---|
| [stage3b2-verified.json](stage3b2-verified.json) | 170159 | `a83dcafab0ab3e724633868bf7ad0d62a41ec7e0ca78043cdd90623c5cafcae1` |
| [stage3b3a-summary.json](stage3b3a-summary.json) | 9902 | `b11844615a3a36f8eca51b71f2f5591e2359934c0e703ccca5a46dd840848419` |

Original CI ran Python 3.12.16, PyTorch 2.7.1+cpu, neuraloperator 2.0.0, NumPy 2.6.0 and SciPy 1.18.1; full installed environment and original test log retained in the tests ZIP. Standalone audit on 2027-01-01 used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0, both scripts passed with zero warnings. Verified: 3 regimes, 300 distinct fresh ICs, 78 raw policy runs, 84 policy summaries, 42 paired comparisons, 6,000 counterfactual branches, 180 timing repeats, 60 timing summaries.

For future reproduction, retrieve original ZIPs without repacking and put the three regime archives in a directory as id.zip, mild.zip, strong.zip. The standalone verifier accepts a JSON map of the unprefixed expected SHA-256 digests. Use the existing verifier and analysis script, pinned above, as described by their argument help. No new invocation is required for this documentation closeout.

Limitations: this is independent recomputation from saved quantities, not an independent rollout from trained checkpoints. Full per-step predicted state vectors for the counterfactuals are absent; the archive retains their recorded scalar summaries, reference data, labels and provenance. A future public, permanent data release may be appropriate for cross-researcher reproducibility, but is distinct from the private backup and the summary files here.
