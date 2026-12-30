# FMA-Exact | Phase 1

Measured suite wall time **172.791 s**, 12 Rust threads. Times include truth generation, search, replay and proof. Build and independent verification are separate.

Errors are maximum absolute errors over every native input in the specified domain. Each cell with a slash gives **error / adjacent decreases** in increasing signed input order. Decreases are descriptive even for decreasing or nonmonotone targets. Equal outputs are allowed.

Coefficients run from the lowest free power to the highest. Estrin exp2 includes the fixed 1. Box radii count ordered native encodings on each side of the listed winner, clipped to finite values. A dash denotes no box. TO counts timed-out calls, including unsuccessful wider searches. The JSON records every attempt, budget, center and node count.

## Suite A — Native BF16 activations

All 64 real-grid checks match the supplied JSON to 1e-13. Tanh uses a magnitude cap of 1 inferred from the paper D4 real replay. Swish and GELU multiply the rounded centered result by x. Paper and Sollya below are native replays with coefficients rounded once to BF16.

Family | D | Clamp | Paper | Sollya | FMA-Exact | Certification | R | TO | Seconds
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
sigmoid_fwd | 3 | 6.0 | 0.009087076025 / 119 | 0.009087076025 / 119 | 0.008064471299 / 120 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.322
sigmoid_fwd | 4 | 5.28125 | 0.005730246515 / 89 | 0.006499362611 / 97 | 0.005611429377 / 91 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.668
sigmoid_fwd | 5 | 5.40625 | 0.007034467484 / 97 | 0.007345826574 / 105 | 0.004811806229 / 94 | PROVEN_OPTIMAL_IN_BOX | 30 | 4 | 5.453
sigmoid_fwd | 6 | 4.90625 | 0.008914964267 / 92 | 0.01040561261 / 102 | 0.004012981192 / 78 | PROVEN_OPTIMAL_IN_BOX | 12 | 3 | 5.228
tanh_fwd | 3 | 2.75 | 0.01458631872 / 104 | 0.01868074596 / 104 | 0.01422599936 / 114 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.319
tanh_fwd | 4 | 2.75 | 0.01178173401 / 88 | 0.01409502917 / 98 | 0.01016338525 / 90 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 1.058
tanh_fwd | 5 | 2.25 | 0.01485573291 / 68 | 0.01238880903 / 72 | 0.008565841494 / 66 | PROVEN_OPTIMAL_IN_BOX | 75 | 4 | 5.316
tanh_fwd | 6 | 2.25 | 0.009390774497 / 66 | 0.0186331435 / 70 | 0.005569659383 / 66 | PROVEN_OPTIMAL_IN_BOX | 12 | 3 | 5.104
sigmoid_bwd | 3 | 4.0 | 0.01149857655 / 269 | 0.006077654922 / 263 | 0.006003970479 / 266 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.392
sigmoid_bwd | 4 | 4.75 | 0.005584704104 / 289 | 0.004690668527 / 292 | 0.002761791266 / 293 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 3.223
sigmoid_bwd | 5 | 4.75 | 0.006997542257 / 294 | 0.01000060862 / 292 | 0.003431610199 / 292 | PROVEN_OPTIMAL_IN_BOX | 12 | 3 | 5.259
sigmoid_bwd | 6 | 4.25 | 0.007862674187 / 275 | 0.004652784769 / 282 | 0.003738353766 / 285 | PROVEN_OPTIMAL_IN_BOX | 2 | 3 | 5.272
tanh_bwd | 3 | 2.0 | 0.04599430618 / 269 | 0.02431061969 / 263 | 0.02401588192 / 266 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.374
tanh_bwd | 4 | 2.25 | 0.02871304522 / 289 | 0.01452631642 / 284 | 0.01066048293 / 284 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 7.944
tanh_bwd | 5 | 2.25 | 0.03182984841 / 284 | 0.04214611457 / 288 | 0.01344143585 / 289 | PROVEN_OPTIMAL_IN_BOX | 5 | 3 | 5.689
tanh_bwd | 6 | 2.25 | 0.03764165347 / 284 | 0.0211896966 / 287 | 0.01225633934 / 284 | PROVEN_OPTIMAL_IN_BOX | 5 | 2 | 4.579
swish_bwd | 3 | 4.75 | 0.02235846694 / 163 | 0.01698048655 / 177 | 0.01499842152 / 166 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.317
swish_bwd | 4 | 5.25 | 0.01917995342 / 188 | 0.01913230011 / 162 | 0.01619205304 / 173 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 1.277
swish_bwd | 5 | 4.75 | 0.01539068946 / 166 | 0.01855028951 / 143 | 0.01211606208 / 151 | PROVEN_OPTIMAL_IN_BOX | 180 | 3 | 5.174
swish_bwd | 6 | 5.0 | 0.02046962367 / 184 | 0.04349884088 / 183 | 0.01448987636 / 174 | PROVEN_OPTIMAL_IN_BOX | 180 | 2 | 4.999
gelu_fwd | 3 | 3.0 | 0.01778136836 / 138 | 0.01286603629 / 134 | 0.0102247654 / 133 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.409
gelu_fwd | 4 | 3.0 | 0.01648000763 / 152 | 0.01118651451 / 137 | 0.00981399387 / 136 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 1.506
gelu_fwd | 5 | 3.0 | 0.06333311841 / 144 | 0.01986517432 / 143 | 0.01118651451 / 147 | PROVEN_OPTIMAL_IN_BOX | 12 | 4 | 5.379
gelu_fwd | 6 | 3.0 | 0.04449193983 / 150 | 0.0386806511 / 157 | 0.01231194645 / 142 | PROVEN_OPTIMAL_IN_BOX | 5 | 4 | 5.408
gelu_bwd | 3 | 3.0 | 0.03309158345 / 169 | 0.02466681964 / 167 | 0.02142853759 / 158 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.414
gelu_bwd | 4 | 3.0 | 0.02625683117 / 168 | 0.0193043528 / 170 | 0.01629593722 / 160 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.675
gelu_bwd | 5 | 3.0 | 0.02504411709 / 164 | 0.0191114835 / 176 | 0.01171820779 / 172 | PROVEN_OPTIMAL_IN_BOX | 12 | 4 | 5.363
gelu_bwd | 6 | 3.0 | 0.03057245552 / 184 | 0.04902544529 / 182 | 0.0151595404 / 178 | PROVEN_OPTIMAL_IN_BOX | 5 | 4 | 5.456
swish_fwd | 3 | 6.0 | 0.04766426106 / 134 | 0.04766426106 / 134 | 0.0275747166 / 137 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.374
swish_fwd | 4 | 5.28125 | 0.02954658359 / 123 | 0.0288161719 / 126 | 0.01908990659 / 128 | PROVEN_GLOBAL_OPTIMAL | — | 1 | 5.113
swish_fwd | 5 | 5.40625 | 0.03397958507 / 133 | 0.03904252548 / 139 | 0.01983870398 / 122 | PROVEN_OPTIMAL_IN_BOX | 12 | 4 | 5.360
swish_fwd | 6 | 4.90625 | 0.0417484568 / 123 | 0.05097357474 / 129 | 0.01804117395 / 123 | PROVEN_OPTIMAL_IN_BOX | 12 | 3 | 5.214

## Suite B — BF16 sigmoid D3

Domain [−6,6]. The split selects by |x| before three FMAs. Both signed joins are constrained. Global status is for the stated split only. The unconstrained row is reused from A.

Mode | Split | Seed | FMA-Exact | Certification | R | TO | Seconds
--- | --- | --- | --- | --- | --- | --- | ---
free | — | 0.009087076025 / 119 | 0.008064471299 / 120 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.000
monotone | — | 0.218500756 / 0 | 0.1262536247 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 2.677
monotone | 2.25 | 0.1262536247 / 0 | 0.1223046671 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.468
monotone | 2.375 | 0.1262536247 / 0 | 0.1233736605 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.769
monotone | 2.5 | 0.1262536247 / 0 | 0.1240772352 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 3.061
monotone | 2.75 | 0.1262536247 / 0 | 0.1240772352 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 5.551
monotone | 3.0 | 0.1262536247 / 0 | 0.1240772352 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 1 | 9.993

## Suite C — Formats and schedules

exp2 on [0,1), rsqrt on [1,4), sin and cos on [0,π/2]. LS is a quantized least-squares seed. D2 Estrin uses RN(u²) and two FMAs.

Target | Format | D | Tree | LS | FMA-Exact | Certification | R | TO | Seconds
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
exp2 | bf16 | 2 | horner | 0.006687398171 / 0 | 0.006687398171 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.135
exp2 | bf16 | 3 | horner | 0.005407887829 / 0 | 0.004950974064 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.145
exp2 | bf16 | 3 | estrin | 0.007963562373 / 0 | 0.007265302891 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.452
exp2 | fp16 | 2 | horner | 0.005482592505 / 0 | 0.003529467505 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.184
exp2 | fp16 | 3 | horner | 0.0008363302585 / 0 | 0.0007011945603 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.269
exp2 | fp16 | 3 | estrin | 0.001170023734 / 0 | 0.001032455805 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 1.191
exp2 | fp16 | 4 | horner | 0.0007750435513 / 0 | 0.000679865167 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 1.164
exp2 | fp16 | 4 | estrin | 0.001139290988 / 0 | 0.0009611508074 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 1 | 10.258
exp2 | e4m3 | 2 | horner | 0.08578643763 / 0 | 0.06137722729 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.047
exp2 | e4m3 | 3 | horner | 0.0847934386 / 0 | 0.06137722729 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.057
exp2 | e4m3 | 3 | estrin | 0.1042555469 / 0 | 0.07360300835 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.074
exp2 | e5m2 | 2 | horner | 0.1387886348 / 0 | 0.1143867426 / 0 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.045
rsqrt | bf16 | 2 | horner | 0.03515625 / 117 | 0.02037649783 / 123 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.114
rsqrt | bf16 | 2 | estrin | 0.03515625 / 116 | 0.02018221009 / 127 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.087
rsqrt | bf16 | 3 | horner | 0.015625 / 127 | 0.009777144111 / 124 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.485
rsqrt | bf16 | 3 | estrin | 0.015625 / 129 | 0.009915865385 / 127 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.377
rsqrt | fp16 | 2 | horner | 0.03710973234 / 961 | 0.01806676359 / 995 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.451
rsqrt | fp16 | 2 | estrin | 0.03759765625 / 963 | 0.01808241441 / 1022 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.286
rsqrt | fp16 | 3 | horner | 0.01220738859 / 1030 | 0.005859375 / 1001 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 2.039
rsqrt | fp16 | 3 | estrin | 0.01221273473 / 1006 | 0.005883380629 / 1020 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 1.231
cos | bf16 | 3 | horner | 0.005498158878 / 190 | 0.004063342747 / 191 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.550
cos | bf16 | 3 | estrin | 0.008184358163 / 194 | 0.005244568964 / 190 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.687
cos | bf16 | 4 | horner | 0.004866805835 / 191 | 0.002991848879 / 191 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 3.500
cos | bf16 | 4 | estrin | 0.007450957298 / 190 | 0.003626938484 / 191 | PROVEN_GLOBAL_OPTIMAL | — | 1 | 5.517
sin | bf16 | 3 | horner | 0.01121527437 / 6 | 0.004015297168 / 3 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 1.139
sin | bf16 | 3 | estrin | 0.01171863296 / 10 | 0.003375777582 / 3 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 0.449
sin | bf16 | 4 | horner | 0.004330557023 / 2 | 0.003344255786 / 1 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 2.068
sin | bf16 | 4 | estrin | 0.006691280347 / 4 | 0.003098296506 / 2 | PROVEN_GLOBAL_OPTIMAL | — | 0 | 8.504

## Coefficient encodings

Each split tuple lists the left three coefficients first.

Task | Baselines | Winner
--- | --- | ---
A sigmoid_fwd D3 bf16 horner | current `0x3e90 0xbd5b 0x3b5e`<br>sollya `0x3e90 0xbd5b 0x3b5e` | `0x3e90 0xbd5c 0x3b62`
A sigmoid_fwd D4 bf16 horner | current `0x3e8b 0xbd25 0xbabd 0x3a07`<br>sollya `0x3e8a 0xbd1c 0xbb09 0x3a16` | `0x3e8b 0xbd25 0xbab6 0x3a04`
A sigmoid_fwd D5 bf16 horner | current `0x3e86 0xbcc5 0xbc30 0x3b2e 0xb932`<br>sollya `0x3e83 0xbc3d 0xbc93 0x3b8c 0xb99b` | `0x3e88 0xbcd9 0xbc2f 0x3b3a 0xb94d`
A sigmoid_fwd D6 bf16 horner | current `0x3e84 0xbc5c 0xbc98 0x3baa 0xba0f 0x37af`<br>sollya `0x3e7f 0x3bcd 0xbd06 0x3c1d 0xba98 0x385b` | `0x3e84 0xbc63 0xbc92 0x3b9b 0xb9e6 0x3751`
A tanh_fwd D3 bf16 horner | current `0x3f92 0xbee5 0x3d74`<br>sollya `0x3f8f 0xbed5 0x3d4f` | `0x3f91 0xbee1 0x3d6c`
A tanh_fwd D4 bf16 horner | current `0x3f8b 0xbea5 0xbcbd 0x3c87`<br>sollya `0x3f8b 0xbea8 0xbc76 0x3c67` | `0x3f8d 0xbeb5 0xbb33 0x3c4b`
A tanh_fwd D5 bf16 horner | current `0x3f8f 0xbece 0x3cc9 0x3c54 0xbaf4`<br>sollya `0x3f81 0xbc81 0xbecb 0x3e49 0xbcf5` | `0x3f8d 0xbecb 0x3dc9 0xbd76 0x3c85`
A tanh_fwd D6 bf16 horner | current `0x3f85 0xbe1c 0xbe77 0x3e0c 0xbce4 0x3b06`<br>sollya `0x3f80 0x3cb0 0xbeea 0x3e76 0xbd36 0x3ae8` | `0x3f85 0xbdf9 0xbe92 0x3e21 0xbd00 0x3b0e`
A sigmoid_bwd D3 bf16 horner | current `0x3e80 0xbd2e 0xbcaa 0x3b86`<br>sollya `0x3e83 0xbd1e 0xbcf0 0x3bc8` | `0x3e83 0xbd20 0xbced 0x3bc6`
A sigmoid_bwd D4 bf16 horner | current `0x3e80 0xbb79 0xbd8f 0x3cb3 0xbb00`<br>sollya `0x3e81 0xbc13 0xbd89 0x3caf 0xbafd` | `0x3e81 0xbc1b 0xbd89 0x3cb1 0xbb02`
A sigmoid_bwd D5 bf16 horner | current `0x3e80 0xbb98 0xbd94 0x3cd3 0xbb5f 0x3925`<br>sollya `0x3e7f 0x3c65 0xbdd0 0x3d27 0xbbd4 0x39c5` | `0x3e80 0xbb9f 0xbd96 0x3cd5 0xbb54 0x38fd`
A sigmoid_bwd D6 bf16 horner | current `0x3e80 0x3c41 0xbdd2 0x3d34 0xbc06 0x3a3f 0xb7d4`<br>sollya `0x3e80 0x3b1d 0xbd98 0x3c80 0x3b8c 0xbae8 0x392a` | `0x3e80 0x3b17 0xbd9a 0x3c89 0x3b7d 0xbae1 0x3929`
A tanh_bwd D3 bf16 horner | current `0x3f80 0xbeae 0xbeaa 0x3e06`<br>sollya `0x3f83 0xbe9e 0xbef0 0x3e48` | `0x3f83 0xbea0 0xbeed 0x3e46`
A tanh_bwd D4 bf16 horner | current `0x3f80 0xbc01 0xbf98 0x3f42 0xbe0f`<br>sollya `0x3f81 0xbd76 0xbf8e 0x3f38 0xbe08` | `0x3f81 0xbd9b 0xbf88 0x3f2e 0xbdfc`
A tanh_bwd D5 bf16 horner | current `0x3f80 0xbdf8 0xbf6d 0x3f21 0xbe1d 0x3c54`<br>sollya `0x3f7f 0x3dce 0xbfc9 0x3f9d 0xbebe 0x3d24` | `0x3f81 0xbdd9 0xbf7d 0x3f23 0xbdfc 0x3b4b`
A tanh_bwd D6 bf16 horner | current `0x3f80 0xbdb9 0xbf86 0x3f47 0xbe6e 0x3d03 0xbada`<br>sollya `0x3f80 0x3d00 0xbfa1 0x3f26 0x3e04 0xbe25 0x3cf9` | `0x3f7d 0x3d0d 0xbf9b 0x3f1f 0x3dfb 0xbe22 0x3cfe`
A swish_bwd D3 bf16 horner | current `0x3f15 0xbe36 0x3c87`<br>sollya `0x3f14 0xbe32 0x3c82` | `0x3f16 0xbe38 0x3c8a`
A swish_bwd D4 bf16 horner | current `0x3f1c 0xbe5a 0x3cf3 0xbabf`<br>sollya `0x3f15 0xbe36 0x3c8d 0xb91e` | `0x3f18 0xbe44 0x3cb1 0xba17`
A swish_bwd D5 bf16 horner | current `0x3f13 0xbe22 0x3b62 0x3b64 0xb9a8`<br>sollya `0x3f06 0xbd5c 0xbd81 0x3ca4 0xbae3` | `0x3f12 0xbe19 0xb8f8 0x3b6d 0xb987`
A swish_bwd D6 bf16 horner | current `0x3f1a 0xbe52 0x3cd5 0xb9fb 0xb90f 0x36fb`<br>sollya `0x3f01 0x3c2e 0xbe04 0x3d49 0xbbf6 0x39df` | `0x3f16 0xbe37 0x3c8a 0xb90b 0xb6b4 0x36a5`
A gelu_fwd D3 bf16 horner | current `0x3eeb 0xbe0c 0x3c57`<br>sollya `0x3ef2 0xbe16 0x3c71` | `0x3efb 0xbe26 0x3c94`
A gelu_fwd D4 bf16 horner | current `0x3ed8 0xbd73 0xbcf5 0x3be9`<br>sollya `0x3ee2 0xbdba 0xbc73 0x3b9f` | `0x3ef4 0xbe0b 0x3b7d 0x3b18`
A gelu_fwd D5 bf16 horner | current `0x3ecb 0x3c92 0xbdd8 0x3d14 0xbb7f`<br>sollya `0x3ecd 0x3c0d 0xbdc9 0x3d0b 0xbb6d` | `0x3ecd 0x3c40 0xbdd2 0x3d13 0xbb7f`
A gelu_fwd D6 bf16 horner | current `0x3eca 0x3cfd 0xbe01 0x3d4d 0xbc05 0x39fb`<br>sollya `0x3ec8 0x3d21 0xbe09 0x3d5b 0xbc0f 0x3a07` | `0x3ec1 0x3d0a 0xbde7 0x3d30 0xbbe7 0x39f5`
A gelu_bwd D3 bf16 horner | current `0x3f78 0xbef2 0x3d8b`<br>sollya `0x3f77 0xbeed 0x3d86` | `0x3f79 0xbef2 0x3d8c`
A gelu_bwd D4 bf16 horner | current `0x3f6e 0xbec6 0x3c89 0x3c17`<br>sollya `0x3f6a 0xbeb2 0xbc0a 0x3c66` | `0x3f6f 0xbec3 0x3c14 0x3c37`
A gelu_bwd D5 bf16 horner | current `0x3f5f 0xbe52 0xbe20 0x3d9b 0xbc11`<br>sollya `0x3f4e 0x3c6b 0xbec2 0x3e27 0xbca9` | `0x3f62 0xbe64 0xbe16 0x3d93 0xbc06`
A gelu_bwd D6 bf16 horner | current `0x3f50 0x3b99 0xbed0 0x3e53 0xbd24 0x3b37`<br>sollya `0x3f48 0x3def 0xbf08 0x3e87 0xbd51 0x3b61` | `0x3f4c 0x3baf 0xbec3 0x3e3f 0xbd0e 0x3b16`
A swish_fwd D3 bf16 horner | current `0x3e90 0xbd5b 0x3b5e`<br>sollya `0x3e90 0xbd5b 0x3b5e` | `0x3e8e 0xbd56 0x3b59`
A swish_fwd D4 bf16 horner | current `0x3e8b 0xbd25 0xbabd 0x3a07`<br>sollya `0x3e8a 0xbd1c 0xbb09 0x3a16` | `0x3e90 0xbd4e 0x3ad3 0x3970`
A swish_fwd D5 bf16 horner | current `0x3e86 0xbcc5 0xbc30 0x3b2e 0xb932`<br>sollya `0x3e83 0xbc3d 0xbc93 0x3b8c 0xb99b` | `0x3e81 0xbca1 0xbc2d 0x3b1e 0xb91b`
A swish_fwd D6 bf16 horner | current `0x3e84 0xbc5c 0xbc98 0x3baa 0xba0f 0x37af`<br>sollya `0x3e7f 0x3bcd 0xbd06 0x3c1d 0xba98 0x385b` | `0x3e84 0xbc58 0xbc95 0x3b9f 0xb9f7 0x3787`
B sigmoid_fwd D3 bf16 horner mono=False split=None | current `0x3e90 0xbd5b 0x3b5e`<br>sollya `0x3e90 0xbd5b 0x3b5e` | `0x3e90 0xbd5c 0x3b62`
B sigmoid_fwd D3 bf16 horner mono=True split=None | linear `0x3dab 0x0000 0x0000` | `0x3e1a 0xbc47 0x3a18`
B sigmoid_fwd D3 bf16 horner mono=True split=2.25 | single_twice `0x3e1a 0xbc47 0x3a18 0x3e1a 0xbc47 0x3a18` | `0x3dc6 0x3d45 0xbc80 0x3e1a 0xbc47 0x3a18`
B sigmoid_fwd D3 bf16 horner mono=True split=2.375 | single_twice `0x3e1a 0xbc47 0x3a18 0x3e1a 0xbc47 0x3a18` | `0x3dba 0x3d5a 0xbc89 0x3e1a 0xbc47 0x39e9`
B sigmoid_fwd D3 bf16 horner mono=True split=2.5 | single_twice `0x3e1a 0xbc47 0x3a18 0x3e1a 0xbc47 0x3a18` | `0x3e09 0x3bf5 0xbb9e 0x3e1a 0xbc47 0x39e9`
B sigmoid_fwd D3 bf16 horner mono=True split=2.75 | single_twice `0x3e1a 0xbc47 0x3a18 0x3e1a 0xbc47 0x3a18` | `0x3e09 0x3bf5 0xbb9e 0x3e1a 0xbc47 0x39e9`
B sigmoid_fwd D3 bf16 horner mono=True split=3.0 | single_twice `0x3e1a 0xbc47 0x3a18 0x3e1a 0xbc47 0x3a18` | `0x3e11 0xb992 0xbb3e 0x3e1a 0xbc47 0x39e9`
C exp2 D2 bf16 horner | least_squares `0x3f2a 0x3ea9` | `0x3f2a 0x3ea9`
C exp2 D3 bf16 horner | least_squares `0x3f32 0x3e69 0x3d9e` | `0x3f31 0x3e75 0x3d8b`
C exp2 D3 bf16 estrin | least_squares `0x3f80 0x3f32 0x3e69 0x3d9e` | `0x3f80 0x3f33 0x3e5d 0x3dab`
C exp2 D2 fp16 horner | least_squares `0x3951 0x3548` | `0x394b 0x355c`
C exp2 D3 fp16 horner | least_squares `0x3990 0x3343 0x2cf4` | `0x3992 0x332b 0x2d18`
C exp2 D3 fp16 estrin | least_squares `0x3c00 0x3990 0x3343 0x2cf4` | `0x3c00 0x398f 0x334f 0x2ce7`
C exp2 D4 fp16 horner | least_squares `0x398b 0x33ba 0x2aaa 0x22e8` | `0x398f 0x337e 0x2bce 0x212e`
C exp2 D4 fp16 estrin | least_squares `0x3c00 0x398b 0x33ba 0x2aaa 0x22e8` | `0x3c00 0x398b 0x33c0 0x2a7f 0x2349`
C exp2 D2 e4m3 horner | least_squares `0x33 0x2a` | `0x33 0x29`
C exp2 D3 e4m3 horner | least_squares `0x33 0x27 0x1a` | `0x33 0x27 0x12`
C exp2 D3 e4m3 estrin | least_squares `0x38 0x33 0x27 0x1a` | `0x38 0x35 0x1b 0x1a`
C exp2 D2 e5m2 horner | least_squares `0x39 0x35` | `0x3a 0x2e`
C rsqrt D2 bf16 horner | least_squares `0x3fa8 0xbecb 0x3d4c` | `0x3fad 0xbeda 0x3d5e`
C rsqrt D2 bf16 estrin | least_squares `0x3fa8 0xbecb 0x3d4c` | `0x3fae 0xbee0 0x3d69`
C rsqrt D3 bf16 horner | least_squares `0x3fc4 0xbf37 0x3e40 0xbc97` | `0x3fca 0xbf46 0x3e58 0xbcaf`
C rsqrt D3 bf16 estrin | least_squares `0x3fc4 0xbf37 0x3e40 0xbc97` | `0x3fc4 0xbf34 0x3e37 0xbc8a`
C rsqrt D2 fp16 horner | least_squares `0x3d3c 0xb653 0x2a54` | `0x3d73 0xb6fd 0x2b39`
C rsqrt D2 fp16 estrin | least_squares `0x3d3c 0xb653 0x2a54` | `0x3d73 0xb6fe 0x2b3b`
C rsqrt D3 fp16 horner | least_squares `0x3e22 0xb9b6 0x31fa 0xa4b0` | `0x3e4e 0xba27 0x32a8 0xa555`
C rsqrt D3 fp16 estrin | least_squares `0x3e22 0xb9b6 0x31fa 0xa4b0` | `0x3e4a 0xba1a 0x3290 0xa53b`
C cos D3 bf16 horner | least_squares `0x3f7f 0x3d11 0xbf1b 0x3de9` | `0x3f80 0x3cd5 0xbf19 0x3de4`
C cos D3 bf16 estrin | least_squares `0x3f7f 0x3d11 0xbf1b 0x3de9` | `0x3f80 0x3b32 0xbf0b 0x3dae`
C cos D4 bf16 horner | least_squares `0x3f80 0x3b73 0xbf04 0x3cc3 0x3ceb` | `0x3f80 0x3b5e 0xbf03 0x3ca1 0x3cf3`
C cos D4 bf16 estrin | least_squares `0x3f80 0x3b73 0xbf04 0x3cc3 0x3ceb` | `0x3f80 0xbaad 0xbf01 0x3c0d 0x3d10`
C sin D3 bf16 horner | least_squares `0xbb14 0x3f83 0xbd8f 0xbde9` | `0xb8ff 0x3f83 0xbd8d 0xbde9`
C sin D3 bf16 estrin | least_squares `0xbb14 0x3f83 0xbd8f 0xbde9` | `0x3b01 0x3f80 0xbd1b 0xbdfd`
C sin D4 bf16 horner | least_squares `0x3973 0x3f7f 0x3cab 0xbe51 0x3ceb` | `0x3b51 0x3f77 0x3dad 0xbe81 0x3d28`
C sin D4 bf16 estrin | least_squares `0x3973 0x3f7f 0x3cab 0xbe51 0x3ceb` | `0x3ad6 0x3f80 0x3bfe 0xbe47 0x3cde`
