import math, torch
import torch.nn as nn
import torch.nn.functional as F

# ── 문제집: 문장 10개로 가르치고 2개는 숨겨 둔다 ──
sea, fruit = ["바다에서", "항구에서", "부두에서"], ["과수원에서", "시장에서", "마트에서"]
all_sents = [[p, "본", j, v] for ps, vs in [(sea, ("탔다", "컸다")), (fruit, ("먹었다", "달았다"))]
             for p in ps for j, v in zip(("배를", "배는"), vs)]
hidden = [["항구에서", "본", "배를", "탔다"], ["시장에서", "본", "배는", "달았다"]]
book = [s for s in all_sents if s not in hidden]
vocab = sorted({w for s in all_sents for w in s})
stoi = {w: i for i, w in enumerate(vocab)}                 # 단어 → 번호

# ── 설정 ──
T, C, H, L = 3, 32, 4, 2      # 문장 길이, 능력치 수, 담당자 수, 층 수

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(C, 3 * C, bias=False)         # W_Q, W_K, W_V를 한 번에
        self.out = nn.Linear(C, C, bias=False)             # W_O
        self.register_buffer("mask", torch.tril(torch.ones(T, T)) == 0)

    def forward(self, x):
        B, t, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)                              # 각각 (B, t, C)
        q, k, v = [m.view(B, t, H, C // H).transpose(1, 2) for m in (q, k, v)]  # (B, H, t, C/H)
        s = q @ k.transpose(-2, -1) / math.sqrt(C // H)                     # (B, H, t, t)
        s = s.masked_fill(self.mask[:t, :t], float("-inf"))                 # 미래 가리기
        a = F.softmax(s, dim=-1)                                            # 퍼센트
        y = (a @ v).transpose(1, 2).reshape(B, t, C)                        # 섞고 이어 붙이기
        return self.out(y)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.attn = Attention()
        self.ffn = nn.Sequential(nn.Linear(C, 4 * C), nn.ReLU(), nn.Linear(4 * C, C))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))                     # 같이 보기
        x = x + self.ffn(self.ln2(x))                      # 혼자 정리
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.E = nn.Embedding(len(vocab), C)               # 능력치 표
        self.P = nn.Embedding(T, C)                        # 번호표
        self.blocks = nn.Sequential(*[Block() for _ in range(L)])
        self.ln = nn.LayerNorm(C)
        self.head = nn.Linear(C, len(vocab), bias=False)   # 단어마다 점수

    def forward(self, ids):
        x = self.E(ids) + self.P(torch.arange(ids.shape[1]))
        return self.head(self.ln(self.blocks(x)))          # (B, t, 단어 수)

# ── 학습 ──
torch.manual_seed(0)
model = GPT()
data = torch.tensor([[stoi[w] for w in s] for s in book])
x, y = data[:, :-1], data[:, 1:]                           # 정답은 한 칸 뒤 단어
opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.1)
for step in range(201):
    logits = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        print(f"{step:3d}바퀴  손실 {loss.item():.3f}")

# ── 시험: 숨겨 둔 문장 ──
print(f"숫자 {sum(p.numel() for p in model.parameters()):,}개")
for s in hidden:
    p = F.softmax(model(torch.tensor([[stoi[w] for w in s[:3]]]))[0, -1], dim=-1)
    print(f"{' '.join(s[:3])} → {vocab[p.argmax()]} {p.max():.0%} (정답 {s[3]})")
