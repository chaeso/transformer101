# 요즘 모델이 쓰는 기법을 하나씩 아주 작게 만들어 확인하는 파일
# 실행: python tiny_modern.py
import math, torch
import torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# [rope] 회전 번호표
def rope(x, pos):                            # x: (단어 수, d)
    d = x.shape[-1]
    speed = 10000 ** (-torch.arange(0, d, 2) / d)  # 바늘별 속도
    angle = pos[:, None] * speed             # 몇 번째 단어인가 × 속도
    a, b = x[:, 0::2], x[:, 1::2]            # 두 칸씩 짝지어 바늘 하나
    cos, sin = angle.cos(), angle.sin()
    return torch.stack([a * cos - b * sin,
                        a * sin + b * cos], -1).flatten(-2)
# [/rope]

# [cache] KV 캐시
def step(x, W, cache):                       # x: 새 단어 하나 (1, d)
    q, k, v = x @ W["q"], x @ W["k"], x @ W["v"]
    cache["k"] = torch.cat([cache["k"], k])  # 지난 K 뒤에 붙이기
    cache["v"] = torch.cat([cache["v"], v])  # 지난 V 뒤에 붙이기
    s = q @ cache["k"].T / math.sqrt(q.shape[-1])
    return F.softmax(s, dim=-1) @ cache["v"]
# [/cache]

# [gqa] 이름표 나눠 쓰기: q는 H명, k와 v는 G명
def gqa(q, k, v):                            # (담당자, 단어 수, d)
    share = q.shape[0] // k.shape[0]         # 몇 명이 같이 쓰나
    k = k.repeat_interleave(share, dim=0)
    v = v.repeat_interleave(share, dim=0)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)
# [/gqa]

# [moe] 전문가 나누기
def moe(x, router, experts, k=2):            # x: (단어 수, C)
    score = F.softmax(router(x), dim=-1)     # 접수처가 전문가별 점수를 냄
    top, who = score.topk(k, dim=-1)         # 상위 k명만 부름
    top = top / top.sum(-1, keepdim=True)    # 합이 1이 되게
    y = torch.zeros_like(x)
    for i, expert in enumerate(experts):
        t, slot = (who == i).nonzero(as_tuple=True)  # 내 단어들
        if len(t):
            y[t] += top[t, slot, None] * expert(x[t])
    return y
# [/moe]

# [spec] 추측 디코딩. big과 small은 자리마다 다음 단어를 돌려주는 함수
def speculative(big, small, ids, n, g=4):
    ids, end, calls = list(ids), len(ids) + n, 0
    while len(ids) < end:
        t, draft = len(ids), list(ids)
        for _ in range(g):
            draft.append(small(draft)[-1])   # 신입이 g개를 먼저 씀
        real = big(draft); calls += 1        # 부장이 한 번에 검토
        ok = 0
        while ok < g and draft[t + ok] == real[t + ok - 1]:
            ok += 1                          # 앞에서부터 맞은 개수
        ids = draft[:t + ok] + [real[t + ok - 1]]  # 부장 말 추가
    return ids[:end], calls
# [/spec]

# [quant] 양자화
def quantize(w, bits):
    top = 2 ** (bits - 1) - 1                # 4비트면 7
    s = w.abs().max() / top                  # 눈금 한 칸의 크기
    q = torch.round(w / s)                   # 저장하는 것은 작은 정수
    return q * s                             # 쓸 때 되돌리기
# [/quant]

# [lora] LoRA
class LoRA(nn.Module):
    def __init__(self, base, r=8):
        super().__init__()
        m, n = base.in_features, base.out_features
        self.base = base.requires_grad_(False)  # 원본은 얼림
        self.A = nn.Parameter(torch.randn(r, m) * 0.01)
        self.B = nn.Parameter(torch.zeros(n, r))
    def forward(self, x):
        return self.base(x) + x @ self.A.T @ self.B.T
# [/lora]

# [grpo] 여러 번 풀고, 평균보다 잘한 풀이를 늘리기
def grpo_step(logits, success, n=8, lr=0.5):
    logits = logits.clone().requires_grad_()
    logp = F.log_softmax(logits, dim=-1)
    pick = torch.multinomial(logp.exp(), n, replacement=True)
    reward = torch.bernoulli(success[pick])  # 맞으면 1, 틀리면 0
    adv = (reward - reward.mean()) / (reward.std() + 1e-6)
    loss = -(adv * logp[pick]).mean()        # 2부의 −log에 점수를 곱함
    loss.backward()
    return logits.detach() - lr * logits.grad
# [/grpo]

# [agent] 에이전트: 도구를 쓰는 while문
def agent(model, tools, question):
    log = [("사용자", question)]
    while True:
        out = model(log)                     # 지금까지의 글을 보고 씀
        log.append(("모델", out))
        if "도구" not in out:                # 도구를 안 찾으면 끝
            return log
        run = tools[out["도구"]]
        log.append(("도구", run(*out["입력"])))  # 실행 결과를 글에 붙임
# [/agent]

# [sparse] 골라 보기
def sparse(q, K, V, k=2):
    s = q @ K.T / math.sqrt(len(q))
    top, idx = s.topk(k)                     # 점수 높은 k개만 남김
    return F.softmax(top, dim=-1) @ V[idx]
# [/sparse]

# [linear] 메모 한 장으로 버티기
def linear_attention(Q, K, V):
    S, out = torch.zeros(K.shape[1], V.shape[1]), []
    for q, k, v in zip(Q, K, V):
        S = S + k[:, None] * v[None, :]      # 메모에 더하고
        out.append(q @ S)                    # 메모만 보고 답함
    return torch.stack(out)
# [/linear]

# [mhc] 가로 합도 1, 세로 합도 1로 맞추기 (Sinkhorn)
def balance(M, times=20):
    M = M.exp()                              # 모두 양수로
    for _ in range(times):
        M = M / M.sum(1, keepdim=True)       # 가로 합을 1로
        M = M / M.sum(0, keepdim=True)       # 세로 합을 1로
    return M
# [/mhc]

# [follow] 쪽지 따라가기: 손으로 만든 층 하나를 몇 번이고 다시 지나간다
def follow(notes, start, times):
    K = torch.eye(len(notes))          # 이름표: 서랍 번호
    V = torch.eye(len(notes))[notes]   # 내용: 쪽지에 적힌 번호
    x = K[start]                       # 지금 손에 든 번호
    for _ in range(times):
        x = F.softmax(10 * x @ K.T, dim=-1) @ V   # 늘 같은 K, V
    return x.argmax().item()
# [/follow]

# [loop] 같은 층을 또 지나가기
def looped(x, blocks, a, b, times=2):
    for block in blocks[:a]: x = block(x)
    for _ in range(times):
        for block in blocks[a:b]: x = block(x)   # 같은 표
    for block in blocks[b:]: x = block(x)
    return x
# [/loop]

# [attnres] 지난 층의 메모를 골라 읽기
def attn_res(memos, w):                      # memos: (지난 층 수, C)
    a = F.softmax(memos @ w, dim=0)          # 어느 층이 필요한가
    return a @ memos
# [/attnres]

# [engram] 두 단어를 열쇠로 표에서 바로 찾기
def engram(ids, table):
    key = ids[:-1] * 1000003 + ids[1:]       # 앞 단어와 지금 단어
    return table[key % len(table)]           # 해시 표에서 한 줄
# [/engram]

# [muon] 쏠린 수정을 골고루 펴기
def spread(G, times=12):
    X = G / G.norm()
    for _ in range(times):
        X = 1.5 * X - 0.5 * X @ X.T @ X
    return X
# [/muon]

# [opd] 학생이 쓴 글을 선생님이 단어마다 채점
def opd_loss(student, teacher):              # (단어 수, 단어장 크기)
    s, t = F.log_softmax(student, -1), F.log_softmax(teacher, -1)
    return (s.exp() * (s - t)).sum(-1).mean()
# [/opd]

# [diff] 빈칸을 여러 개씩 채우며 쓰기
def fill(model, n, steps=4, MASK=-1):
    ids = torch.full((n,), MASK)             # 전부 빈칸으로 시작
    for _ in range(steps):
        sure, best = F.softmax(model(ids), -1).max(-1)
        sure[ids != MASK] = -1               # 이미 채운 칸은 건너뜀
        pick = sure.topk(n // steps).indices # 자신 있는 칸부터
        ids[pick] = best[pick]
    return ids
# [/diff]

# [swiglu] 피드포워드의 새 부품: 한쪽이 다른 쪽을 여닫는 문이 된다
def swiglu(x, W1, W2, W3):
    return (F.silu(x @ W1) * (x @ W2)) @ W3
# [/swiglu]

# [rmsnorm] LayerNorm에서 평균 빼기를 없앤 것
def rmsnorm(x, g):
    return g * x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
# [/rmsnorm]


if __name__ == "__main__":
    same = lambda a, b: "같음" if torch.allclose(a, b, atol=1e-4) else "다름"
    d = 8

    q, k = torch.randn(1, d), torch.randn(1, d)
    s = lambda m, n: (rope(q, torch.tensor([m])) @ rope(k, torch.tensor([n])).T).item()
    print(f"RoPE: 5번과 3번 {s(5, 3):.4f}, 105번과 103번 {s(105, 103):.4f}, 5번과 1번 {s(5, 1):.4f}")

    X = torch.randn(6, d); W = {n: torch.randn(d, d) for n in "qkv"}
    cache = {"k": torch.empty(0, d), "v": torch.empty(0, d)}
    one = torch.cat([step(x[None], W, cache) for x in X])
    full = F.scaled_dot_product_attention(X @ W["q"], X @ W["k"], X @ W["v"], is_causal=True)
    print("KV 캐시: 한 단어씩 계산한 결과가 전체를 다시 계산한 결과와", same(one, full))

    q, k, v = torch.randn(8, 5, 4), torch.randn(2, 5, 4), torch.randn(2, 5, 4)
    print("GQA: 질문 8명, 이름표 2명, 출력", tuple(gqa(q, k, v).shape), "/ 캐시는 4분의 1")

    C, N = 16, 8
    router, experts = nn.Linear(C, N), nn.ModuleList(
        nn.Sequential(nn.Linear(C, 4 * C), nn.ReLU(), nn.Linear(4 * C, C)) for _ in range(N))
    print(f"MoE: 전문가 {N}명 중 2명만 계산, 출력", tuple(moe(torch.randn(5, C), router, experts).shape))

    nxt = lambda a, b: (3 * a + 7 * b + 1) % 50
    big = lambda ids: [nxt(a, b) for a, b in zip([0] + ids, ids)]
    small = lambda ids: [nxt(a, b) if (a + b) % 5 else 0 for a, b in zip([0] + ids, ids)]
    plain = [1, 2]
    for _ in range(60): plain.append(big(plain)[-1])
    got, calls = speculative(big, small, [1, 2], 60)
    print("추측: 결과가 같은가", got == plain, f"/ 큰 모델 호출 60번 대신 {calls}번")

    w = torch.randn(10000)
    print("양자화: 평균 오차", ", ".join(f"{b}비트 {(w - quantize(w, b)).abs().mean():.4f}" for b in (8, 4, 2)))

    layer = LoRA(nn.Linear(1024, 1024, bias=False), r=8)
    train = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    print(f"LoRA: 원래 {1024 * 1024:,}개, 새로 배우는 것 {train:,}개 ({train / 1024 / 1024:.1%})")

    logits, success = torch.zeros(3), torch.tensor([0.1, 0.4, 0.9])
    for _ in range(60): logits = grpo_step(logits, success)
    print("GRPO: 찍기, 암산, 차근차근의 확률", [f"{p:.0%}" for p in F.softmax(logits, -1)])

    Q = torch.tensor([[1., 0], [1, 1], [2, 1]])
    K = torch.tensor([[2., 0], [0, 1], [1, 0]])
    V = torch.tensor([[10., 0], [5, 5], [5, 5]])
    think = lambda log: ({"도구": "계산기", "입력": (7500, 3, 10)} if log[-1][0] == "사용자"
                         else f"{log[-1][1]:,.0f}원입니다.")
    log = agent(think, {"계산기": lambda a, b, c: a / b * c}, "배 3개에 7,500원이면 10개는?")
    print("에이전트: ", " / ".join(f"{who}: {what}" for who, what in log))

    print("골라 보기: 전부", [round(x, 2) for x in (F.softmax(Q[2] @ K.T / 2 ** .5, -1) @ V).tolist()],
          "/ 상위 2개만", [round(x, 2) for x in sparse(Q[2], K, V).tolist()])
    print("메모 한 장:", linear_attention(Q, K, V)[2].tolist(), "/ 원래 순서",
          (torch.tril(Q @ K.T) @ V)[2].tolist())

    x0 = torch.rand(4); raw = x0.clone(); bal = x0.clone()
    for _ in range(60):
        M = torch.randn(4, 4) * 0.5
        raw = M.exp() / 4 @ raw; bal = balance(M) @ bal
    print(f"mHC: 60층 뒤 합: 그냥 섞기 {raw.sum() / x0.sum():,.0f}배, 합을 맞춘 섞기 {bal.sum() / x0.sum():.2f}배")

    blocks = [nn.Linear(4, 4) for _ in range(6)]
    print("쪽지: 3번 서랍에서 네 장 따라가면", follow([4, 6, 7, 5, 2, 0, 3, 1], 2, 4) + 1, "번 서랍")
    print("반복: 층 6개로 9번 계산, 출력", tuple(looped(torch.randn(2, 4), blocks, 2, 5).shape))
    print("골라 읽기: 지난 층 5개를 한 줄로, 출력", tuple(attn_res(torch.randn(5, C), torch.randn(C)).shape))
    ids = torch.tensor([11, 42, 7, 11, 42])
    e = engram(ids, torch.randn(4096, C))
    print("Engram: 같은 두 단어는 같은 줄:", same(e[0], e[3]))

    G = torch.randn(4, 4) @ torch.diag(torch.tensor([10., 3, 1, .3]))
    sv = lambda m: [round(v, 2) for v in torch.linalg.svdvals(m).tolist()]
    print("Muon: 방향별 크기", sv(G), "->", sv(spread(G)))
    a = torch.randn(3, 10)
    print(f"OPD: 똑같으면 {opd_loss(a, a):.3f}, 다르면 {opd_loss(a, torch.randn(3, 10)):.3f}")
    goal = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6])
    seen = []
    def writer(ids): seen.append(int((ids == -1).sum())); return F.one_hot(goal, 10) * torch.rand(8, 1) * 9
    print("디퓨전: 다 맞게 채웠나", torch.equal(fill(writer, 8), goal), "/ 남은 빈칸", seen, "-> 0")
    x = torch.randn(2, C)
    print("SwiGLU: 출력", tuple(swiglu(x, torch.randn(C, 32), torch.randn(C, 32), torch.randn(32, C)).shape),
          f"/ RMSNorm 뒤 크기 {rmsnorm(x * 100, 1.0).pow(2).mean().sqrt():.2f}")
