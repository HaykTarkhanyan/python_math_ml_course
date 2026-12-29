"""Every number LLM-14 prints, computed from published configs or on a toy, and asserted (used by anatomy_figs.py).

Configs, all read again on 2026-12-29 from huggingface.co/<name>/raw/main/config.json:
  openai-community/gpt2             12 layers, 12 heads x 64
  tiiuae/falcon-7b                  32 layers, 71 heads x 64 (hidden 4,544), multi_query: one KV head
  unsloth/llama-3-8b                32 layers, 32 heads x 128, 8 KV heads (Meta's own repo is gated; same values as the
                                    Llama 3 paper, Table 3)
  deepseek-ai/DeepSeek-V3           61 layers, 128 heads; kv_lora_rank 512, qk_rope_head_dim 64, qk_nope_head_dim 128,
                                    v_head_dim 128; 256 routed + 1 shared expert, 8 per token; card: 671B / 37B
  deepseek-ai/DeepSeek-V3.2         the same, plus index_topk 2048, index_head_dim 128
  openai/gpt-oss-20b                24 layers, hidden 2,880, 64 heads x 64, 8 KV heads, sliding_window 128 in every other
                                    layer; 32 experts of width 2,880, 4 per token; model card Table 1: 20.91B / 3.61B
  Qwen/Qwen4-35B-A3B                40 layers (30 linear_attention, 10 full_attention with an indexer), 16 heads x 256,
                                    2 KV heads, indexer_budget 2048, 256 experts, 8 per token + 1 shared; card: 35B / 3B
  deepseek-ai/DeepSeek-V4.1-Flash   890 bytes of growing cache per token, 552B / 16B (arXiv 2609.19969, abstract)
  moonshotai/Kimi-K3.1-Pro          2.8T / 104B, 16 of 896 experts (model card)
  mistralai/Mixtral-8x7B-v0.1       47B / 13B, 2 of 8 experts (arXiv 2401.04088)
"""
import numpy as np

from anatomy_common import check

B16 = 2                    # bytes per number in 16 bits
CTX = 131072               # 128K tokens
MTOK = 1048576             # 1M tokens
HBM_GBS, TFLOPS = 1000, 100           # the round-number GPU of the prefill / decode example


def kv(layers, kv_heads, head_dim):
    """Bytes per token: one key and one value per KV head per layer, 16-bit."""
    return 2 * layers * kv_heads * head_dim * B16


def softmax(x):
    e = np.exp(np.asarray(x, float) - np.max(x))
    return e / e.sum()


def r2(a, n=2):
    return np.round(np.asarray(a, float), n).tolist()


def phases():
    """One user, Llama 3 8B in 16 bits, a GPU with round numbers: 1,000 GB/s and 100 TFLOP/s."""
    n, params, w = 4096, 8e9, 16.0
    pre_arith = 2 * params * n / (TFLOPS * 1e12)
    pre_mem = w / HBM_GBS
    cache = kv(32, 8, 128) * n / 1e9
    dec_arith = 2 * params / (TFLOPS * 1e12)
    dec_mem = (w + cache) / HBM_GBS
    check("prefill: TFLOPs, arithmetic s, memory s", (round(2 * params * n / 1e12, 1), round(pre_arith, 2), pre_mem),
          (65.5, 0.66, 0.016))
    check("cache of 4,096 tokens, GB", round(cache, 2), 0.54)
    check("decode: arithmetic ms, memory ms", (round(dec_arith * 1e3, 2), round(dec_mem * 1e3, 1)), (0.16, 16.5))
    check("decode, tokens per second", round(1 / dec_mem), 60)
    check("decode: share of the time the arithmetic is busy, %", round(100 * dec_arith / dec_mem), 1)
    check("100 tokens of answer, s", round(100 * dec_mem, 2), 1.65)
    # the prompt-caching run of video 03 (llms/02_decoding, 6 Nov 2026)
    check("cache as a share of what one decode pass reads, %", round(100 * cache / (w + cache)), 3)
    check("still to prefill after a cache hit", 3310 - 3200, 110)
    check("skipped, %", round(100 * 3200 / 3310), 97)
    check("price of request 2 against request 1, %", round(100 * 0.000276 / 0.000520), 53)
    check("input price of request 2 with cached tokens at half price, % of request 1", round(100 * (110 + 3200 / 2) / 3310), 52)
    check("cached tokens in blocks of 128", 3200 / 128, 25)
    return {"prefill_s": pre_arith, "decode_ms": dec_mem * 1e3}


def cache_bills():
    R = {"gpt2": kv(12, 12, 64), "falcon": kv(32, 1, 64), "falcon_mha": kv(32, 71, 64),
         "llama": kv(32, 8, 128), "llama_mha": kv(32, 32, 128)}
    check("GPT-2 KV bytes per token", R["gpt2"], 36864)
    check("Falcon-7B MQA vs MHA", (R["falcon"], R["falcon_mha"], R["falcon_mha"] / R["falcon"]), (8192, 581632, 71))
    check("Llama 3 8B GQA vs MHA", (R["llama"], R["llama_mha"], R["llama_mha"] / R["llama"]), (131072, 524288, 4))
    # MLA
    check("MLA numbers per layer and token, stored / if multi-head", (512 + 64, 128 * (192 + 128)), (576, 40960))
    R["dsv3_mla"], R["dsv3_mha"] = 576 * B16 * 61, 40960 * B16 * 61
    check("DeepSeek-V3 MLA vs MHA", (R["dsv3_mla"], R["dsv3_mha"], round(R["dsv3_mha"] / R["dsv3_mla"])),
          (70272, 4997120, 71))
    check("DeepSeek-V3 at 128K, GB", (round(R["dsv3_mla"] * CTX / 1e9, 1), round(R["dsv3_mha"] * CTX / 1e9)), (9.2, 655))
    check("rebuild one old token: 128 keys and 128 values of 128", 512 * (128 * 128 + 128 * 128), 16777216)
    check("multi-head: rebuilt part and position part", (2 * 128 * 128, 128 * 64, 2 * 128 * 128 + 128 * 64), (32768, 8192, 40960))
    check("folded: 128 queries in, 128 mixed latents out, millions", round(2 * 128 * 128 * 512 / 1e6, 1), 16.8)
    # sliding window
    per_layer = 2 * 8 * 64 * B16
    check("gpt-oss-20b per layer and token", per_layer, 2048)
    full, mixed = 24 * per_layer * CTX, 12 * per_layer * CTX + 12 * per_layer * 128
    check("gpt-oss-20b at 128K, GB", (round(full / 1e9, 1), round(mixed / 1e9, 1)), (6.4, 3.2))
    check("the 12 windowed layers together, MB", round(12 * per_layer * 128 / 1e6, 1), 3.1)
    check("reach of 12 windowed layers", 12 * (128 - 1), 1524)
    R["gptoss"] = 12 * per_layer
    check("gpt-oss-20b, growing part per token", R["gptoss"], 24576)
    # hybrid: Qwen4-35B-A3B
    R["qwen4"], R["qwen4_full"] = kv(10, 2, 256), kv(40, 2, 256)
    check("Qwen4 per token: 10 layers / all 40", (R["qwen4"], R["qwen4_full"]), (20480, 81920))
    check("Qwen4 at 1M tokens, GB: 10 layers / all 40", (round(R["qwen4"] * MTOK / 1e9, 1), round(R["qwen4_full"] * MTOK / 1e9, 1)),
          (21.5, 85.9))
    check("vLLM's 80 GiB for the same", R["qwen4_full"] * MTOK / 2 ** 30, 80)
    check("fixed state of one linear layer, numbers", 32 * 128 * 128, 524288)
    check("one full layer, numbers per token", 2 * 2 * 256, 1024)
    state, per_token = 524288 * 4, 1024 * B16                 # config.json: mamba_ssm_dtype float32, the rest bfloat16
    check("state in MiB, attention per token in KiB, break-even in tokens", (state / 2 ** 20, per_token / 2 ** 10, state / per_token),
          (2, 2, 1024))
    check("cache against state at 1M tokens", MTOK * per_token / state, 1024)
    S, k, v = np.array([[5, 0], [0, 3.0]]), np.array([0.6, 0.8]), np.array([1, 1.0])          # Karen, the delta rule
    check("Karen: the difference", (v - S @ k).round(2).tolist(), [-2, -1.4])
    check("Karen: the new state", (S + np.outer(v - S @ k, k)).round(2).tolist(), [[3.8, -1.6], [-0.84, 1.88]])
    # sparse attention: DeepSeek-V3.2, one layer, one new token at 128K
    dense = CTX * 576 * B16
    index = CTX * 128 * 1
    chosen = 2048 * 576 * B16
    check("read per layer, MB: everything / index keys / chosen", (round(dense / 1e6), round(index / 1e6, 1), round(chosen / 1e6, 1)),
          (151, 16.8, 2.4))
    check("read with sparse attention, MB", round((index + chosen) / 1e6, 1), 19.1)
    check("times less", round(dense / (index + chosen), 1), 7.9)
    check("the cache itself grows, %", round(100 * 128 / (576 * 2)), 11)
    check("share of 128K that 2,048 tokens are, %", round(100 * 2048 / CTX, 1), 1.6)
    R["dsv41"] = 890
    check("DeepSeek-V3 over V4.1-Flash", round(R["dsv3_mla"] / R["dsv41"]), 79)
    # the 890 rebuilt: config.json (kv_source_layer_ids 2, 8, 14, 20; compress_ratios 2, 2, 2, 1; head_dim 512; index_head_dim
    # 128) and arXiv 2609.19969, section 2.4.4 (4 bits, one 8-bit scale per 16 for the latent; MXFP4, one per 32, for the index)
    latent, key = 512 / 2 + 512 / 16, 128 / 2 + 128 / 32
    check("V4.1-Flash: latent, index key, bytes", (latent, key, latent + key), (288, 68, 356))
    check("V4.1-Flash: entries per token, bytes per token", (3 * 0.5 + 1, (3 * 0.5 + 1) * (latent + key)), (2.5, R["dsv41"]))
    # like with like: the same design in 16-bit numbers and without index keys, then the bits, then the index keys
    R["dsv41_16bit"] = int(2.5 * 512 * B16)
    check("V4.1-Flash in 16 bits, no index keys", R["dsv41_16bit"], 2560)
    check("V3 to V4.1-Flash: design", round(R["dsv3_mla"] / 2560), 27)
    check("4-bit latents only, bytes; bits save", (2.5 * latent, round(2560 / (2.5 * latent), 1)), (720, 3.6))
    check("index keys, bytes", 2.5 * key, 170)
    check("GPT-2 over V4.1-Flash, both 16-bit", round(R["gpt2"] / 2560), 14)
    check("state against cache at 1M tokens", round(1024 * MTOK / 524288), 2048)
    return R


# ---------------------------------------------------------------- toys: shared keys, MLA, linear attention, sparse
K3 = np.array([[2, 0], [0, 2], [1, 1]], float)            # fluffy, blue, creature
V3 = np.array([[1, 0], [0, 1], [1, 1]], float)
QS = np.array([[1, 0], [0, 1]], float)

MLA_H = np.array([1, 2, 0, 1], float)
MLA_DOWN = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], float)
MLA_UP = [np.array([[1, 0], [1, 1]], float), np.array([[0, 1], [2, 0]], float)]
MLA_Q = np.array([1, 1], float)

LIN = {"kA": [1, 0], "vG": [2, 1], "kB": [0, 1], "vV": [0, 3], "vY": [5, 0]}

SP_WORDS = ["The", "door", "code", "is", "4812", ".", "Lunch", "was", "soup", "."]
SP_INDEX = [0.1, 1.8, 2.1, 0.3, 2.4, 0.0, 0.2, 0.1, 0.4, 0.0]
SP_CHOSEN_SCORES = [1.0, 2.0, 3.0]


def toys():
    a = np.array([softmax(K3 @ q) for q in QS])
    check("shared keys: scores", (K3 @ QS.T).T.tolist(), [[2, 0, 1], [0, 2, 1]])
    check("shared keys: weights", r2(a), [[0.67, 0.09, 0.24], [0.09, 0.67, 0.24]])
    check("shared keys: outputs", r2(a @ V3), [[0.91, 0.33], [0.33, 0.91]])

    c = MLA_DOWN @ MLA_H
    k = [u @ c for u in MLA_UP]
    check("MLA toy: latent", c.tolist(), [1, 3])
    check("MLA toy: keys", [x.tolist() for x in k], [[1, 4], [3, 2]])
    check("MLA toy: score, rebuilt", float(MLA_Q @ k[0]), 5)
    check("MLA toy: folded query", (MLA_UP[0].T @ MLA_Q).tolist(), [2, 1])
    check("MLA toy: score, folded", float((MLA_UP[0].T @ MLA_Q) @ c), 5)

    V, c1, c2 = np.array([[1, 0], [1, 1]], float), np.array([1, 3], float), np.array([3, 1], float)
    check("MLA values: widen each, then mix", (0.5 * (V @ c1) + 0.5 * (V @ c2)).tolist(), [2, 4])
    check("MLA values: each widened", ((V @ c1).tolist(), (V @ c2).tolist()), ([1, 4], [3, 4]))
    check("MLA values: mix, then widen once", ((0.5 * c1 + 0.5 * c2).tolist(), (V @ (0.5 * c1 + 0.5 * c2)).tolist()), ([2, 2], [2, 4]))

    kA, vG, kB, vV, vY = (np.array(LIN[x], float) for x in ("kA", "vG", "kB", "vV", "vY"))
    S1 = np.outer(vG, kA) + np.outer(vV, kB)
    check("state after two facts", S1.tolist(), [[2, 0], [1, 3]])
    check("read Ani", (S1 @ kA).tolist(), [2, 1])
    S_add = S1 + np.outer(vY, kA)
    check("just add: state, read Ani", (S_add.tolist(), (S_add @ kA).tolist()), ([[7, 0], [1, 3]], [7, 1]))
    err = vY - S1 @ kA
    S2 = S1 + np.outer(err, kA)
    check("delta rule: error, state, read Ani, read Aram", (err.tolist(), S2.tolist(), (S2 @ kA).tolist(), (S2 @ kB).tolist()),
          ([3, -1], [[5, 0], [0, 3]], [5, 0], [0, 3]))
    # softmax replaced by a function of q and of k alone: (2, 1), (0, 1) and q (1, 1) after that function (toy)
    f1, f2, fq = np.array([2, 1], float), np.array([0, 1], float), np.array([1, 1], float)
    check("linear attention with a sum: scores, sum from the running total, weights",
          (float(fq @ f1), float(fq @ f2), float(fq @ (f1 + f2)), r2([fq @ f1 / 4, fq @ f2 / 4])), (3, 1, 4, [0.75, 0.25]))

    kC, vC = np.array([0.6, 0.8]), np.array([1, 1], float)       # a third person in a two-number key space
    S3 = S2 + np.outer(vC - S2 @ kC, kC)
    check("third key: what the state gives before writing", r2(S2 @ kC), [3.0, 2.4])
    check("third key: state", r2(S3), [[3.8, -1.6], [-0.84, 1.88]])
    check("third key: read Karen, read Ani", (r2(S3 @ kC), r2(S3 @ kA)), ([1.0, 1.0], [3.8, -0.84]))

    order = np.argsort(SP_INDEX)[::-1][:3]
    check("sparse toy: chosen", sorted(SP_WORDS[i] for i in order), ["4812", "code", "door"])
    w = softmax(SP_CHOSEN_SCORES)
    check("sparse toy: weights", r2(w), [0.09, 0.24, 0.67])


# ---------------------------------------------------------------- experts
R_SCORES = [2.0, 0.5, 1.0, -1.0]
E_OUT = {0: [4, 0], 2: [0, 2]}
AFF = np.array([[0.9, 0.8, 0.2], [0.8, 0.7, 0.3], [0.9, 0.6, 0.5], [0.7, 0.2, 0.6]])
BIAS = np.array([-0.2, 0.0, 0.1])


def moe():
    p = softmax(R_SCORES)
    check("router: softmax", r2(p), [0.61, 0.14, 0.22, 0.03])
    t = [0, 2]
    check("router: top 2", sorted(np.argsort(p)[::-1][:2].tolist()), t)
    w = p[t] / p[t].sum()
    check("router: rescaled", (round(p[t].sum(), 2), r2(w)), (0.83, [0.73, 0.27]))
    out = w[0] * np.array(E_OUT[0]) + w[1] * np.array(E_OUT[2])
    check("router: output", r2(out), [2.92, 0.54])
    # balancing with a bias: one expert per token
    before, after = AFF.argmax(1), (AFF + BIAS).argmax(1)
    check("loads without / with the bias", (np.bincount(before, minlength=3).tolist(), np.bincount(after, minlength=3).tolist()),
          ([4, 0, 0], [1, 2, 1]))
    check("who gets token 1..4 with the bias", after.tolist(), [1, 1, 0, 2])
    check("scores plus bias", r2(AFF + BIAS, 1), [[0.7, 0.8, 0.3], [0.6, 0.7, 0.4], [0.7, 0.6, 0.6], [0.5, 0.2, 0.7]])
    # gpt-oss-20b from its config, biases included
    h, L, E, V = 2880, 24, 32, 201088
    att = (h * 4096 + 4096) + 2 * (h * 512 + 512) + (4096 * h + h)
    exp = 3 * (h * h + h)
    parts = {"attention": L * att, "experts_all": L * E * exp, "experts_used": L * 4 * exp, "table": V * h}
    small = L * (h * E + E + 2 * h) + h                          # routers and norms
    total = parts["attention"] + parts["experts_all"] + 2 * parts["table"] + small
    used = parts["attention"] + parts["experts_used"] + parts["table"] + small
    check("one expert, millions", round(3 * h * h / 1e6, 1), 24.9)
    check("attention, billions", round(parts["attention"] / 1e9, 2), 0.64)
    check("all experts / used, billions", (round(parts["experts_all"] / 1e9, 2), round(parts["experts_used"] / 1e9, 2)), (19.12, 2.39))
    check("one token table, billions", round(parts["table"] / 1e9, 2), 0.58)
    check("total / used, billions (model card: 20.91 and 3.61)", (round(total / 1e9, 2), round(used / 1e9, 2)), (20.91, 3.61))
    check("experts' share of the model, %", round(100 * parts["experts_all"] / total), 91)
    check("GFLOPs per token: used / if dense", (round(2 * 3.6), round(2 * 21)), (7, 42))
    one = 3 * 2048 * 512
    check("Qwen4: one expert (M), all experts (B), share of 35B %", (round(one / 1e6, 1), round(one * 256 * 40 / 1e9, 1),
                                                                     round(100 * one * 256 * 40 / 35e9)), (3.1, 32.2, 92))
    touch = {b: 1 - (28 / 32) ** b for b in (1, 2, 4, 8, 16, 32)}
    check("experts touched by a batch, %", [round(100 * v) for v in touch.values()], [12, 23, 41, 66, 88, 99])
    ratio = [round(a / b, 1) for a, b in ((47, 13), (671, 37), (21, 3.6), (35, 3), (552, 16), (2800, 104))]
    check("stored / used", ratio, [3.6, 18.1, 5.8, 11.7, 34.5, 26.9])
    return {**parts, "total": total, "used": used, "touched": touch}


def flash():
    n = 128000
    check("scores of one head, billions", round(n * n / 1e9, 1), 16.4)
    check("GB in 16 bits, one head / 32 heads", (round(n * n * 2 / 1e9, 1), round(32 * n * n * 2 / 1e9)), (32.8, 1049))
    check("tiles per side, tiles, KiB per tile in 32 bits", (n / 64, (n // 64) ** 2, 64 * 64 * 4 / 1024), (2000, 4_000_000, 16))
    check("one grid of 1,024 tokens, MB in 16 bits", round(1024 * 1024 * 2 / 1e6, 1), 2.1)
    check("108 processors x 192 KB, MB", round(108 * 192 / 1000), 21)
    check("A100: bandwidth ratio, size ratio", (round(19 / 1.5), 40e9 / 20e6), (13, 2000))
    check("Dao et al. Figure 2: arithmetic %, traffic, time", (round(100 * (75.2 / 66.6 - 1)), round(40.3 / 4.4, 1), round(41.7 / 7.3, 1)),
          (13, 9.2, 5.7))
    grid = 1024 * 1024 * 2 / 1e6                              # MB in 16 bits
    check("Figure 2's attention layer: grids, GB for all, trips", (16 * 64, round(16 * 64 * grid / 1e3, 1), round(40.3e3 / (16 * 64 * grid))),
          (1024, 2.1, 19))
    e, v = np.array([1, 3, 2, 4.0]), np.array([10, 20, 30, 40.0])       # e^score, and the values
    check("tile 1: sum, weighted", (e[:2].sum(), (e[:2] * v[:2]).sum()), (4, 70))
    check("tile 2: sum, weighted", (e[2:].sum(), (e[2:] * v[2:]).sum()), (6, 220))
    check("both ways", ((e * v).sum() / e.sum(), float((e / e.sum()) @ v)), (29, 29))


def serving():
    per_user = kv(32, 8, 128) * 4096 / 1e9
    check("cache per user, GB", round(per_user, 2), 0.54)
    check("users to match the weights", round(16 / per_user), 30)
    fit, fit_mha = int((80 - 16) / per_user), int((80 - 16) / (4 * per_user))
    check("users on an 80 GB GPU: 8 KV heads / 32", (fit, fit_mha), (119, 29))
    # 32 users on the round-number GPU: the weights are read once per pass, every cache once
    mem, ar = (16 + 32 * per_user) / HBM_GBS, 32 * 2 * 8e9 / (TFLOPS * 1e12)
    check("32 users: GB read, ms, arithmetic ms", (round(16 + 32 * per_user, 1), round(mem * 1e3), round(ar * 1e3, 1)), (33.2, 33, 5.1))
    check("32 users: tokens per second, times one user", (round(32 / mem), round(32 / mem / (HBM_GBS / (16 + per_user)))), (964, 16))
    # batching: three slots, one token per step and request
    need = {"A": 2, "B": 8, "C": 4, "D": 5, "E": 3, "F": 2}
    names, slots = list(need), 3
    static, t0 = [], 0
    for g in range(0, len(names), slots):
        group = names[g:g + slots]
        static += [(s, x, t0, t0 + need[x]) for s, x in enumerate(group)]
        t0 += max(need[x] for x in group)
    free, cont = [0] * slots, []
    for x in names:
        s = int(np.argmin(free))
        cont.append((s, x, free[s], free[s] + need[x]))
        free[s] += need[x]
    tokens = sum(need.values())
    check("tokens", tokens, 24)
    check("steps: static / continuous", (t0, max(free)), (13, 9))
    check("busy, %", (round(100 * tokens / (slots * t0)), round(100 * tokens / (slots * max(free)))), (62, 89))
    check("D starts at step", (dict((x, a) for _, x, a, _ in static)["D"] + 1, dict((x, a) for _, x, a, _ in cont)["D"] + 1), (9, 3))
    # pages: 48 token slots, three requests, up to 16 tokens each
    used = [5, 9, 3]
    pages = [-(-u // 4) for u in used]
    check("pages", (pages, 4 * sum(pages), sum(used)), ([2, 3, 1], 24, 17))
    check("used share, %: reserved / pages", (round(100 * 17 / 48), round(100 * 17 / 24)), (35, 71))
    p = 0.9
    chain = lambda k: sum(p ** i for i in range(k + 1))
    check("chain of guesses, p = 0.9: 1, 3, 4 guesses", tuple(round(chain(k), 2) for k in (1, 3, 4)), (1.9, 3.44, 4.1))
    check("the terms", tuple(round(p ** i, 2) for i in (1, 2, 3, 4)), (0.9, 0.81, 0.73, 0.66))
    check("0.537 GB per user: 32 users, fits, fits multi-head", (round(32 * 0.537, 1), int(64 / 0.537), int(64 / (4 * 0.537))),
          (17.2, 119, 29))
    check("GLM-5.4: numbers per layer and token, experts used 1 in", (512 + 64, 256 // 8), (576, 32))
    check("GQA paper: times faster than multi-head", round(1.51 / 0.28, 1), 5.4)
    check("MTP: tokens per pass at 85% and 90%", (1 + 0.85, 1 + 0.90), (1.85, 1.90))
    return {"fit": fit, "fit_mha": fit_mha, "static": static, "cont": cont, "steps": (t0, max(free)), "used": used, "pages": pages}


def everything():
    out = {"phases": phases(), "cache_bytes_per_token": cache_bills(), "moe": moe(), "serving": serving()}
    toys()
    flash()
    return out
