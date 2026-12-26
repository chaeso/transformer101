# 루프 트랜스포머 실험: 같은 층을 여러 번 지나면 정말 더 깊이 생각할까?
# 실행: python tiny_loop.py   (PyTorch만 있으면 됩니다. CPU로 1분 안팎)
#
# 문제: 서랍 8개에 쪽지가 한 장씩 있고, 쪽지에는 다음에 열 서랍 번호가 적혀 있다.
#       3번 서랍에서 시작해 쪽지를 네 장 따라가면 어느 서랍인가?
import sys, torch, torch.nn as nn, torch.nn.functional as F

N, HOPS, C = 8, 4, 64                                # 서랍 수, 따라갈 쪽지 최대 장수, 숫자 폭
torch.manual_seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

class Block(nn.Module):                              # 3부에서 본 한 층: 어텐션 + 피드포워드
    def __init__(self):
        super().__init__()
        self.qkv, self.out = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.ff = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)
    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, 4, C // 4).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, C))
        return x + self.ff(self.n2(x))

class LoopNet(nn.Module):
    def __init__(self, layers, times):
        super().__init__()
        self.blocks, self.times = nn.ModuleList(Block() for _ in range(layers)), times
        self.pos, self.note, self.hop = nn.Embedding(N + 1, C), nn.Embedding(N, C), nn.Embedding(HOPS + 1, C)
        self.head = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, N))

    # [loopnet]
    def forward(self, notes, start, hops):
        ask = self.note(start) + self.hop(hops)
        first = torch.cat([self.note(notes), ask[:, None]], 1)
        first = first + self.pos.weight   # 문제: 쪽지들 + 질문
        x = torch.zeros_like(first)
        for _ in range(self.times):       # 몇 번 지날까
            x = x + first                 # 문제를 다시 보여 줌
            for block in self.blocks:     # 늘 같은 층, 같은 숫자
                x = block(x)
        return self.head(x[:, -1])
    # [/loopnet]

def problems(B, hops=None):
    order = torch.rand(B, N).argsort(1)              # 여덟 서랍을 한 바퀴 도는 길
    notes = torch.empty_like(order).scatter_(1, order, order.roll(-1, 1))
    at = torch.randint(N, (B,))                      # 시작 위치
    hops = torch.randint(1, HOPS + 1, (B,)) if hops is None else torch.full((B,), hops)
    pick = lambda i: order.gather(1, (i % N)[:, None])[:, 0]
    return notes, pick(at), hops, pick(at + hops)    # 쪽지, 시작 서랍, 장수, 정답

def train(layers, times, steps=2400):
    net = LoopNet(layers, times)
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    slow = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps)
    for step in range(steps):
        if step == steps // 3: early = score(net)    # 셋 중 하나만 배웠을 때
        *q, answer = problems(128)
        loss = F.cross_entropy(net(*q), answer)      # 마지막 답만 채점한다
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); slow.step()
    return net, early

@torch.no_grad()
def score(net):                                      # 쪽지 1, 2, 3, 4장일 때 맞힌 비율
    out = []
    for h in range(1, HOPS + 1):
        *q, answer = problems(4000, h)
        out.append(f"{(net(*q).argmax(-1) == answer).float().mean():4.0%}")
    return " ".join(out)

if __name__ == "__main__":
    for name, layers, times in [("층 1개를 한 번", 1, 1), ("층 1개를 네 번", 1, 4), ("층 4개를 한 번씩", 4, 1)]:
        net, early = train(layers, times)
        print(f"{name} 지나는 모델, 층의 숫자 {sum(p.numel() for p in net.blocks.parameters()):,}개")
        print("  따라간 쪽지    1장  2장  3장  4장")
        print("  800번 배운 뒤 ", early)
        print("  2400번 배운 뒤", score(net), flush=True)
