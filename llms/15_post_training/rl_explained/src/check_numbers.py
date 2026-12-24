"""All numbers of the running example on the RL pages ("What is 17 + 25?"), so that every hand calculation can be checked.

    ./ma/.venv/Scripts/python.exe llms/15_post_training/rl_explained/src/check_numbers.py     # ~10 s (most of it importing torch)

Prints them and checks the PyTorch loss shown on page 3 against the values calculated by hand there.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)
names = ["42", "32", "41", "don't know"]
p0 = np.array([0.30, 0.50, 0.15, 0.05])


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def step(p, weights, lr=1.0):
    """One policy-gradient step on the logits: weights = {answer index: advantage}, one sample each, averaged."""
    z, g = np.log(p), np.zeros(4)
    for a, w in weights.items():
        g += w * (np.eye(4)[a] - p)
    return softmax(z + lr * g / len(weights))


print("== page 1: one nudge")
print("start            ", p0)
print("42, reward 1     ", step(p0, {0: 1.0}))
print("32, reward 0     ", step(p0, {1: 0.0}))
print("gradient for '42'", np.eye(4)[0] - p0)
print("42 with adv +0.7 ", step(p0, {0: 0.7}))
print("32 with adv -0.3 ", step(p0, {1: -0.3}))
print("rewards 11 / 10: sample 32 with reward 10, lr 0.1:", step(p0, {1: 10.0}, 0.1), " sample 42 with 11, lr 0.1:", step(p0, {0: 11.0}, 0.1))
exact = p0 * (np.array([1, 0, 0, 0]) - 0.30)
print("exact gradient of the expected reward", exact)
for label, r in (("rewards 1/0", np.array([1., 0, 0, 0])), ("rewards 11/10", np.array([11., 10, 10, 10]))):
    for b_label, b in (("no baseline", 0.0), ("baseline = mean", (p0 * r).sum())):
        g = (r - b)[:, None] * (np.eye(4) - p0)          # gradient estimate if answer a is the one sample
        mean = (p0[:, None] * g).sum(0)
        sd = np.sqrt((p0[:, None] * (g - mean) ** 2).sum(0))
        print(f"{label:14s} {b_label:16s} mean {mean}  spread of the first number {sd[0]:.2f}")

print("\n== page 2: surprises along the answer")
for label, v, R in (("right", [0.30, 0.35, 0.85, 0.95], 1.0), ("wrong", [0.30, 0.35, 0.05, 0.02], 0.0)):
    nxt = v[1:] + [R]
    d = np.array(nxt) - np.array(v)
    print(label, "surprises", d, "sum", d.sum())
    for lam in (0.0, 0.5, 0.95, 1.0):
        a, run = [], 0.0
        for x in d[::-1]:
            run = x + lam * run
            a.append(run)
        print("   lambda", lam, np.array(a[::-1]))

print("\n== page 2: clip, epsilon 0.2")
for p_old, p_new, A in ((0.30, 0.33, 0.7), (0.30, 0.45, 0.7), (0.30, 0.20, 0.7), (0.50, 0.45, -0.3), (0.50, 0.30, -0.3), (0.50, 0.70, -0.3)):
    r = p_new / p_old
    un, cl = r * A, np.clip(r, 0.8, 1.2) * A
    print(f"p {p_old}->{p_new} A {A:+}: ratio {r:.2f}, unclipped {un:+.3f}, clipped {cl:+.3f}, min {min(un, cl):+.3f}, learns: {un <= cl + 1e-12}")

print("\n== page 2: judging the new model with old answers")
new = np.array([0.45, 0.38, 0.13, 0.04])
print("ratios", new / p0, " estimate", (np.array([30, 50, 15, 5]) * new / p0 * np.array([1, 0, 0, 0])).sum() / 100)

print("\n== page 2: reusing one lucky sample again and again (step size 0.1)")
adv_dk = 1 - (0.30 + 0.05)  # grade 1 minus the average grade, when "I don't know" gets a 1 by mistake
for clip in (False, True):
    p, track = p0.copy(), [p0[3]]
    for k in range(20):
        r = p[3] / p0[3]
        on = (not clip) or r < 1.2
        p = softmax(np.log(p) + 0.1 * (r * adv_dk * (np.eye(4)[3] - p) if on else 0))
        track.append(p[3])
    print("clip" if clip else "none", [round(float(track[i]), 3) for i in (0, 1, 2, 3, 4, 5, 10, 15, 20)], "last ratio", round(track[-1] / p0[3], 2))
print("reward model: difference 0, 1.1, 3 ->", [round(float(1 / (1 + np.exp(-d))), 3) for d in (0, 1.1, 3)])
print("KL cost, beta 0.1: 0.30 -> 0.90:", round(0.1 * np.log(3), 3), " 0.0001 -> 0.5:", round(0.1 * np.log(5000), 3))

print("\n== page 3: groups of 8")
for right in (1, 3, 4, 7, 8, 0):
    r = np.array([1.0] * right + [0.0] * (8 - right))
    m, s = r.mean(), r.std()
    if s:
        print(f"{right} of 8 right: mean {m:.3f} std {s:.3f}  with std: right {(1 - m) / s:+.2f} wrong {(0 - m) / s:+.2f}   without: right {1 - m:+.3f} wrong {-m:+.3f}")
    else:
        print(f"{right} of 8 right: mean {m:.3f} std 0: all advantages 0")
print("how much a group teaches:", [round(k * (1 - k / 8) / np.sqrt(k / 8 * (1 - k / 8)), 2) for k in range(1, 8)])
hi, lo = 0.625 / np.sqrt(0.375 * 0.625), -0.375 / np.sqrt(0.375 * 0.625)
print("filler in all 8:", round(3 * hi + 5 * lo, 6), " 'carry 1' in 3 right and 1 wrong:", round(3 * hi + lo, 2), " no carry, 4 wrong:", round(4 * lo, 2))
print("groups of 8 without a right answer at 2% solved:", round(0.98 ** 8, 2))
print("push per token, wrong answer, adv -0.77: 100 tokens", -0.77 / 100, " 1000 tokens", -0.77 / 1000)
print("clip 0.2: 0.01 ->", 0.01 * 1.2, " 0.9 ->", 0.9 * 1.2)
print("1.001^1000 =", 1.001 ** 1000, " 0.999^1000 =", 0.999 ** 1000)

print("\n== page 3: the PyTorch loss")
import torch  # noqa: E402  (slow import, only needed here)


def grpo_loss(logp_new, logp_old, rewards, mask, eps=0.2):
    adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)
    ratio = torch.exp(logp_new - logp_old)
    adv = adv.unsqueeze(1)
    objective = torch.min(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv)
    return -(objective * mask).sum() / mask.sum()


rewards = torch.tensor([1.0, 0, 0, 1, 0, 0, 0, 1])
mask = torch.ones(8, 5)
mask[1, 3:] = 0  # the second answer is only three tokens long
old = torch.full((8, 5), -1.0)
new = old.clone().requires_grad_(True)
loss = grpo_loss(new, old, rewards, mask)
loss.backward()
adv = (rewards - rewards.mean()) / rewards.std(unbiased=False)
print("advantages", adv.numpy(), " tokens", int(mask.sum()))
print("gradient per token, right answer", new.grad[0].numpy(), " short wrong answer", new.grad[1].numpy())
assert torch.allclose(new.grad, -adv.unsqueeze(1) * mask / mask.sum(), atol=1e-5), "loss gradient differs from advantage / number of tokens"
print("checked: at the start each token is pushed by its answer's advantage / number of tokens, exactly REINFORCE with a group baseline")
