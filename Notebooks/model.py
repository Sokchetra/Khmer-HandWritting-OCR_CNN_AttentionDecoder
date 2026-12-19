"""
Model definition: CNN encoder (+ BiGRU) and attention decoder.
Kept in its own file so training.ipynb and evaluation.ipynb build exactly the same network.
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import EOS, PAD, SOS, UNK
from torchvision.models import resnet34, ResNet34_Weights

class Encoder(nn.Module):
    def __init__(self, enc_dim):
        super().__init__()
        # ImageNet-pretrained ResNet34: it already knows strokes, curves and corners
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)

        # Our lines are grayscale (1 channel) but ResNet expects colour (3 channels),
        # so add up the 3 colour filters of the first layer into a single filter
        conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        conv1.weight.data = net.conv1.weight.data.sum(dim=1, keepdim=True)

        # ResNet halves height AND width in layer2 and layer3. A text line needs its width
        # kept, so these two layers halve only the height. The pretrained weights still fit.
        for layer in (net.layer2, net.layer3):
            layer[0].conv1.stride = (2, 1)
            layer[0].downsample[0].stride = (2, 1)

        # Stop after layer3: height 64 -> 4 and width / 4, same shape as before
        self.cnn = nn.Sequential(conv1, net.bn1, net.relu, net.maxpool,
                                 net.layer1, net.layer2, net.layer3)
        self.proj = nn.Linear(256 * 4, enc_dim)            # 256 channels x 4 rows per column
        self.rnn = nn.GRU(enc_dim, enc_dim // 2, batch_first=True, bidirectional=True)

    def forward(self, x, widths):
        f = self.cnn(x)                                    # (B, C, 4, W/4)
        B, C, H, W = f.shape
        f = f.permute(0, 3, 1, 2).reshape(B, W, C * H)     # one vector per horizontal position
        f = self.rnn(self.proj(f))[0]                      # (B, W/4, enc_dim)
        # mask marks real positions (True) vs. white padding added when batching
        lengths = torch.clamp(torch.div(widths + 3, 4, rounding_mode="floor"), max=W).to(x.device)
        mask = torch.arange(W, device=x.device)[None, :] < lengths[:, None]
        return f, mask


class Attention(nn.Module):
    """Additive (Bahdanau) attention: score = v . tanh(W_enc * enc + W_dec * h)."""
    def __init__(self, enc_dim, dec_dim, att_dim):
        super().__init__()
        self.w_enc = nn.Linear(enc_dim, att_dim, bias=False)
        self.w_dec = nn.Linear(dec_dim, att_dim)
        self.v = nn.Linear(att_dim, 1, bias=False)

    def forward(self, enc, enc_proj, h, mask):
        scores = self.v(torch.tanh(enc_proj + self.w_dec(h).unsqueeze(1))).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)           # never attend to padding
        alpha = F.softmax(scores, dim=-1)                  # (B, W/4) attention weights
        context = torch.bmm(alpha.unsqueeze(1), enc).squeeze(1)
        return context, alpha


class Decoder(nn.Module):
    def __init__(self, vocab_size, enc_dim, dec_dim, emb_dim, att_dim, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.att = Attention(enc_dim, dec_dim, att_dim)
        self.cell = nn.GRUCell(emb_dim + enc_dim, dec_dim)
        self.init_h = nn.Linear(enc_dim, dec_dim)
        self.out = nn.Linear(dec_dim + enc_dim, vocab_size)
        self.drop = nn.Dropout(dropout)

    def init_state(self, enc, mask):
        # start from the average of the real (non-padding) encoder positions
        m = mask.unsqueeze(-1).float()
        return torch.tanh(self.init_h((enc * m).sum(1) / m.sum(1).clamp(min=1)))

    def step(self, y_prev, h, enc, enc_proj, mask):
        context, alpha = self.att(enc, enc_proj, h, mask)
        h = self.cell(torch.cat([self.drop(self.emb(y_prev)), context], dim=-1), h)
        logits = self.out(self.drop(torch.cat([h, context], dim=-1)))
        return logits, h, alpha


class CNNAttnOCR(nn.Module):
    def __init__(self, vocab_size, enc_dim=256, dec_dim=256, emb_dim=128, att_dim=256, dropout=0.2):
        super().__init__()
        self.encoder = Encoder(enc_dim)
        self.decoder = Decoder(vocab_size, enc_dim, dec_dim, emb_dim, att_dim, dropout)
        self.char_drop = 0.2    # chance of hiding the previous character during training

    def forward(self, x, widths, tgt, tf_ratio=1.0):
        """Training pass. tgt starts with <sos>. Returns logits, attention weights and the encoder mask."""
        enc, mask = self.encoder(x, widths)
        enc_proj = self.decoder.att.w_enc(enc)             # computed once, reused at every step
        h = self.decoder.init_state(enc, mask)
        y, outs, alphas = tgt[:, 0], [], []
        for t in range(tgt.size(1) - 1):
            logits, h, alpha = self.decoder.step(y, h, enc, enc_proj, mask)
            outs.append(logits)
            alphas.append(alpha)
            # teacher forcing: feed the true previous character, otherwise the model's own guess
            y = tgt[:, t + 1] if random.random() < tf_ratio else logits.argmax(-1)
            # hide some previous characters so the decoder cannot rely on the text alone
            if self.training and self.char_drop > 0:
                hide = torch.rand(y.shape, device=y.device) < self.char_drop
                y = y.masked_fill(hide, UNK)
        return torch.stack(outs, dim=1), torch.stack(alphas, dim=1), mask

    @torch.no_grad()
    def greedy_decode(self, x, widths, max_len):
        """Inference: no ground truth, pick the most likely character at each step."""
        enc, mask = self.encoder(x, widths)
        enc_proj = self.decoder.att.w_enc(enc)
        h = self.decoder.init_state(enc, mask)
        y = torch.full((x.size(0),), SOS, dtype=torch.long, device=x.device)
        done = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        seqs = []
        for _ in range(max_len):
            logits, h, _ = self.decoder.step(y, h, enc, enc_proj, mask)
            y = logits.argmax(-1)
            seqs.append(y)
            done |= y == EOS
            if done.all():
                break
        return torch.stack(seqs, dim=1).tolist()
